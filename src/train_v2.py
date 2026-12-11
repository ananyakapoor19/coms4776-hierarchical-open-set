"""Model V2: decoupled dual-encoder (CLIP ViT-B/32 super + ConvNeXt-Small sub cosine head)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Small_Weights, convnext_small
from tqdm import tqdm

from augment import build_train_preprocess, mixed_ce
from checkpointing import last_path, load_training_checkpoint, save_training_checkpoint
from paths import DATA_EVAL, IMAGE_ROOT, RUNS_DIR, SPLITS_MAIN
from train_linear_probe import confidence_probs, load_split_rows, pick_device, seen_labels
from train_v1 import build_sub_to_super, hierarchy_loss

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_cnn_backbone(pretrained: bool = True):
    """Build ConvNeXt-Small feature extractor and explicit bicubic transforms."""
    weights = ConvNeXt_Small_Weights.DEFAULT if pretrained else None
    backbone = convnext_small(weights=weights)
    feature_dim = backbone.classifier[2].in_features
    # Keep LayerNorm2d + Flatten; replace linear head with CosineHead in DualEncoder.
    backbone.classifier = nn.Sequential(
        backbone.classifier[0],
        backbone.classifier[1],
    )
    eval_preprocess = T.Compose(
        [
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.CenterCrop(224),
            T.Lambda(lambda img: img.convert("RGB") if isinstance(img, Image.Image) else img),
            T.ToTensor(),
            T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )
    return backbone, feature_dim, eval_preprocess


class DualImageDataset(Dataset):
    """Loads each image with separate CLIP and ConvNeXt transforms."""

    def __init__(
        self,
        rows: list[dict],
        image_root: Path,
        clip_preprocess,
        cnn_preprocess,
        super_to_idx: dict[str, int],
        sub_to_idx: dict[str, int],
    ):
        self.rows = rows
        self.image_root = image_root
        self.clip_preprocess = clip_preprocess
        self.cnn_preprocess = cnn_preprocess
        self.super_to_idx = super_to_idx
        self.sub_to_idx = sub_to_idx

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.image_root / row["image_path"]).convert("RGB")
        return (
            self.clip_preprocess(image),
            self.cnn_preprocess(image),
            self.super_to_idx[row["super_label"]],
            self.sub_to_idx[row["sub_label"]],
            row["image_path"],
        )


class CosineHead(nn.Module):
    """Normalized feature & weight cosine-similarity classifier for balanced fine-grained logits."""

    def __init__(self, dim: int, n_classes: int, scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, dim=-1)
        w_norm = F.normalize(self.weight, dim=-1)
        return self.scale * (x_norm @ w_norm.t())


class DualEncoder(nn.Module):
    """Decoupled CLIP (super) and ConvNeXt-Small (sub) encoders with differential LR support."""

    def __init__(
        self,
        clip_backbone,
        cnn_backbone,
        cnn_dim: int,
        n_super: int,
        n_sub: int,
        *,
        cosine_scale: float = 20.0,
        freeze_backbones: bool = False,
    ):
        super().__init__()
        self.clip_backbone = clip_backbone
        self.cnn_backbone = cnn_backbone
        self.freeze_backbones = freeze_backbones

        # Never train the unused CLIP text tower.
        for name, param in self.clip_backbone.named_parameters():
            if not name.startswith("visual."):
                param.requires_grad = False
            else:
                param.requires_grad = not freeze_backbones

        for param in self.cnn_backbone.parameters():
            param.requires_grad = not freeze_backbones

        self.super_head = nn.Linear(clip_backbone.visual.output_dim, n_super)
        self.sub_head = CosineHead(cnn_dim, n_sub, scale=cosine_scale)

    def encode_clip(self, images: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbones:
            with torch.no_grad():
                features = self.clip_backbone.encode_image(images)
        else:
            features = self.clip_backbone.encode_image(images)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def encode_cnn(self, images: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbones:
            with torch.no_grad():
                features = self.cnn_backbone(images)
        else:
            features = self.cnn_backbone(images)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def forward(self, clip_images: torch.Tensor, cnn_images: torch.Tensor):
        clip_feat = self.encode_clip(clip_images)
        cnn_feat = self.encode_cnn(cnn_images)
        return self.super_head(clip_feat), self.sub_head(cnn_feat), clip_feat, cnn_feat


def _sample_lam(alpha: float) -> float:
    if alpha <= 0:
        return 1.0
    return float(torch.distributions.Beta(alpha, alpha).sample())


def apply_dual_mixup_cutmix(
    clip_images: torch.Tensor,
    cnn_images: torch.Tensor,
    super_y: torch.Tensor,
    sub_y: torch.Tensor,
    *,
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
):
    """Apply the exact same Mixup/CutMix permutation and weight to both encoders and label levels."""
    if mix_prob <= 0 or (mixup_alpha <= 0 and cutmix_alpha <= 0) or random.random() > mix_prob:
        return clip_images, cnn_images, super_y, super_y, sub_y, sub_y, 1.0

    batch = clip_images.size(0)
    index = torch.randperm(batch, device=clip_images.device)
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < 0.5)

    if use_cutmix:
        lam = _sample_lam(cutmix_alpha)
        cut_rat = math.sqrt(max(1.0 - lam, 0.0))
        cx_frac = random.random()
        cy_frac = random.random()

        # Apply matching fractional CutMix box to both resolutions.
        def _cutmix_tensor(imgs: torch.Tensor) -> tuple[torch.Tensor, float]:
            _, _, h, w = imgs.shape
            cut_w = max(1, int(w * cut_rat))
            cut_h = max(1, int(h * cut_rat))
            cx = int(cx_frac * w)
            cy = int(cy_frac * h)
            x1 = max(cx - cut_w // 2, 0)
            y1 = max(cy - cut_h // 2, 0)
            x2 = min(cx + cut_w // 2, w)
            y2 = min(cy + cut_h // 2, h)
            out = imgs.clone()
            out[:, :, y1:y2, x1:x2] = imgs[index, :, y1:y2, x1:x2]
            actual_lam = 1.0 - ((x2 - x1) * (y2 - y1) / (w * h))
            return out, actual_lam

        mixed_clip, lam_clip = _cutmix_tensor(clip_images)
        mixed_cnn, lam_cnn = _cutmix_tensor(cnn_images)
        lam = 0.5 * (lam_clip + lam_cnn)
    else:
        lam = _sample_lam(mixup_alpha)
        mixed_clip = lam * clip_images + (1.0 - lam) * clip_images[index]
        mixed_cnn = lam * cnn_images + (1.0 - lam) * cnn_images[index]

    return mixed_clip, mixed_cnn, super_y, super_y[index], sub_y, sub_y[index], lam


def train_one_epoch(
    model: DualEncoder,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    sub_to_super: torch.Tensor,
    lambda_sub: float,
    lambda_hier: float,
    *,
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
    use_mix: bool,
    use_amp: bool,
) -> float:
    model.train()
    # Keep unused CLIP text tower in eval mode; set visual & cnn backbones per freeze flag.
    model.clip_backbone.eval()
    if not model.freeze_backbones:
        model.clip_backbone.visual.train()
        model.cnn_backbone.train()
    else:
        model.cnn_backbone.eval()

    total_loss = 0.0
    total = 0
    sub_to_super = sub_to_super.to(device)
    amp_device = "cuda" if device.type == "cuda" else "cpu"

    for clip_images, cnn_images, super_y, sub_y, _ in tqdm(loader, desc="train", leave=False):
        clip_images = clip_images.to(device, non_blocking=True)
        cnn_images = cnn_images.to(device, non_blocking=True)
        super_y = super_y.to(device, non_blocking=True)
        sub_y = sub_y.to(device, non_blocking=True)

        if use_mix:
            clip_images, cnn_images, super_a, super_b, sub_a, sub_b, lam = apply_dual_mixup_cutmix(
                clip_images,
                cnn_images,
                super_y,
                sub_y,
                mixup_alpha=mixup_alpha,
                cutmix_alpha=cutmix_alpha,
                mix_prob=mix_prob,
            )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(amp_device, enabled=use_amp):
            super_logits, sub_logits, _, _ = model(clip_images, cnn_images)
            if use_mix:
                loss_sup = mixed_ce(criterion, super_logits, super_a, super_b, lam)
                loss_sub = mixed_ce(criterion, sub_logits, sub_a, sub_b, lam)
            else:
                loss_sup = criterion(super_logits, super_y)
                loss_sub = criterion(sub_logits, sub_y)
            loss = loss_sup + lambda_sub * loss_sub
            if lambda_hier > 0:
                loss = loss + lambda_hier * hierarchy_loss(super_logits, sub_logits, sub_to_super)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = clip_images.size(0)
        total_loss += float(loss.item()) * batch_size
        total += batch_size

    return total_loss / max(total, 1)


@torch.no_grad()
def write_predictions(
    model: DualEncoder,
    loader: DataLoader,
    device: torch.device,
    labels: dict,
    path: Path,
    tau: float,
):
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        stream.write(json.dumps({"labels": labels}) + "\n")
        for clip_images, cnn_images, _, _, image_paths in tqdm(loader, desc="predict", leave=False):
            clip_images = clip_images.to(device, non_blocking=True)
            cnn_images = cnn_images.to(device, non_blocking=True)
            super_logits, sub_logits, _, _ = model(clip_images, cnn_images)
            super_probs = confidence_probs(super_logits, tau)
            sub_probs = confidence_probs(sub_logits, tau)
            for image_path, s_prob, f_prob in zip(image_paths, super_probs, sub_probs):
                stream.write(
                    json.dumps(
                        {
                            "image_path": image_path,
                            "super": [float(x) for x in s_prob.tolist()],
                            "sub": [float(x) for x in f_prob.tolist()],
                        }
                    )
                    + "\n"
                )


def score_report(splits_dir: Path, pred_path: Path, split: str) -> dict:
    result = subprocess.run(
        [sys.executable, str(DATA_EVAL), "score", str(splits_dir), str(pred_path), "--split", split],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def build_optimizer(model: DualEncoder, lr: float, backbone_lr_mult: float, weight_decay: float):
    """AdamW with 10x smaller LR on pretrained backbones than on new classification heads."""
    head_params = list(model.super_head.parameters()) + list(model.sub_head.parameters())
    param_groups = [{"params": head_params, "lr": lr, "weight_decay": weight_decay}]

    if not model.freeze_backbones:
        backbone_params = [
            p for p in model.clip_backbone.visual.parameters() if p.requires_grad
        ] + [p for p in model.cnn_backbone.parameters() if p.requires_grad]
        param_groups.append(
            {
                "params": backbone_params,
                "lr": lr * backbone_lr_mult,
                "weight_decay": weight_decay,
            }
        )
    return torch.optim.AdamW(param_groups)


def run_variant(args, lambda_hier: float, tag: str) -> dict:
    device = pick_device()
    use_amp = (not args.no_amp) and device.type == "cuda"
    labels = json.loads((args.splits_dir / "labels.json").read_text())
    super_seen, sub_seen = seen_labels(labels)
    fit_rows = [
        row
        for row in load_split_rows(args.splits_dir / "splits.csv", "fit")
        if row["super_label"] != "novel" and row["sub_label"] != "novel"
    ]
    with (args.splits_dir / "splits.csv").open(newline="") as stream:
        val_rows = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    sub_to_super = build_sub_to_super(fit_rows, super_seen, sub_seen)

    clip_backbone, _, clip_eval_preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained
    )
    clip_backbone = clip_backbone.to(device)
    cnn_backbone, cnn_dim, cnn_eval_preprocess = build_cnn_backbone(pretrained=True)
    cnn_backbone = cnn_backbone.to(device)

    clip_train_preprocess = build_train_preprocess(
        clip_eval_preprocess,
        hflip=not args.no_hflip,
        randaugment_magnitude=args.randaugment,
    )
    cnn_train_preprocess = build_train_preprocess(
        cnn_eval_preprocess,
        hflip=not args.no_hflip,
        randaugment_magnitude=args.randaugment,
    )

    model = DualEncoder(
        clip_backbone,
        cnn_backbone,
        cnn_dim,
        len(super_seen),
        len(sub_seen),
        cosine_scale=args.cosine_scale,
        freeze_backbones=args.freeze_backbones,
    ).to(device)

    super_to_idx = {name: i for i, name in enumerate(super_seen)}
    sub_to_idx = {name: i for i, name in enumerate(sub_seen)}

    train_loader = DataLoader(
        DualImageDataset(
            fit_rows,
            args.image_root,
            clip_train_preprocess,
            cnn_train_preprocess,
            super_to_idx,
            sub_to_idx,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_mapped = [
        {
            **row,
            "super_label": row["super_label"] if row["super_label"] != "novel" else super_seen[0],
            "sub_label": row["sub_label"] if row["sub_label"] != "novel" else sub_seen[0],
        }
        for row in val_rows
    ]
    val_loader = DataLoader(
        DualImageDataset(
            val_mapped,
            args.image_root,
            clip_eval_preprocess,
            cnn_eval_preprocess,
            super_to_idx,
            sub_to_idx,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(
        model,
        lr=args.lr,
        backbone_lr_mult=args.backbone_lr_mult,
        weight_decay=args.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        if args.cosine_lr
        else None
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    output_dir = args.output_dir / tag
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    start_epoch = 1
    ckpt_path = last_path(output_dir)
    if args.resume and ckpt_path.exists():
        ckpt = load_training_checkpoint(ckpt_path, map_location=device)
        model.super_head.load_state_dict(ckpt["super_head"])
        model.sub_head.load_state_dict(ckpt["sub_head"])
        if "clip_visual" in ckpt:
            model.clip_backbone.visual.load_state_dict(ckpt["clip_visual"])
        if "cnn_backbone" in ckpt:
            model.cnn_backbone.load_state_dict(ckpt["cnn_backbone"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"[{tag}] resumed from {ckpt_path} at epoch {start_epoch}")

    def _export_payload(epoch: int | None = None, include_opt: bool = False) -> dict:
        payload = {
            "model": "v2_dual_encoder",
            "tag": tag,
            "clip_model": args.clip_model,
            "clip_pretrained": args.clip_pretrained,
            "cosine_scale": args.cosine_scale,
            "freeze_backbones": args.freeze_backbones,
            "backbone_lr_mult": args.backbone_lr_mult,
            "lambda_sub": args.lambda_sub,
            "lambda_hier": lambda_hier,
            "super_seen": super_seen,
            "sub_seen": sub_seen,
            "tau": args.tau,
            "super_head": model.super_head.state_dict(),
            "sub_head": model.sub_head.state_dict(),
            "history": history,
        }
        if not args.freeze_backbones:
            payload["clip_visual"] = model.clip_backbone.visual.state_dict()
            payload["cnn_backbone"] = model.cnn_backbone.state_dict()
        if epoch is not None:
            payload["epoch"] = epoch
        if include_opt:
            payload["optimizer"] = optimizer.state_dict()
            payload["scheduler"] = scheduler.state_dict() if scheduler is not None else None
        return payload

    for epoch in range(start_epoch, args.epochs + 1):
        use_mix = epoch <= args.epochs - args.mixup_off_epochs
        loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            sub_to_super,
            args.lambda_sub,
            lambda_hier,
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            mix_prob=args.mix_prob,
            use_mix=use_mix,
            use_amp=use_amp,
        )
        if scheduler is not None:
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": loss, "mixup": use_mix})
        print(f"[{tag}] epoch {epoch}: train_loss={loss:.4f} mixup={use_mix}")
        save_training_checkpoint(ckpt_path, _export_payload(epoch=epoch, include_opt=True))

    torch.save(_export_payload(), output_dir / "v2.pt")

    if not val_rows:
        print(f"[{tag}] no val split rows; saved checkpoint to {output_dir / 'v2.pt'}")
        return {"tag": tag, "lambda_hier": lambda_hier, "val": None, "pred_path": None}

    pred_path = output_dir / f"predictions_val_tau_{args.tau:.2f}.jsonl"
    write_predictions(model, val_loader, device, labels, pred_path, args.tau)
    report = score_report(args.splits_dir, pred_path, "val")
    (output_dir / "val_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{tag}] val report:\n{json.dumps(report, indent=2)}")
    return {"tag": tag, "lambda_hier": lambda_hier, "val": report, "pred_path": str(pred_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_MAIN)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "v2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4, help="LR for new classification heads")
    parser.add_argument(
        "--backbone-lr-mult",
        type=float,
        default=0.1,
        help="Backbone LR multiplier relative to head LR (proposal: 0.1 = 10x smaller)",
    )
    parser.add_argument("--freeze-backbones", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup", type=float, default=0.2)
    parser.add_argument("--cutmix", type=float, default=1.0)
    parser.add_argument("--mix-prob", type=float, default=0.5)
    parser.add_argument("--mixup-off-epochs", type=int, default=3)
    parser.add_argument("--randaugment", type=int, default=9)
    parser.add_argument("--no-hflip", action="store_true")
    parser.add_argument("--lambda-sub", type=float, default=1.0)
    parser.add_argument("--lambda-hier", type=float, default=0.5)
    parser.add_argument("--cosine-scale", type=float, default=20.0)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--clip-model", default="ViT-B-32")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["no_hier", "hier"],
        choices=["no_hier", "hier"],
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from variant checkpoint_last.pt if present",
    )
    args = parser.parse_args()

    results = []
    if "no_hier" in args.variants:
        results.append(run_variant(args, lambda_hier=0.0, tag="no_hier"))
    if "hier" in args.variants:
        results.append(run_variant(args, lambda_hier=args.lambda_hier, tag="hier"))

    summary_path = args.output_dir / "summary.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
