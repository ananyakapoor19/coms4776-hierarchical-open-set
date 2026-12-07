"""Model V1: frozen CLIP + hierarchical residual adapters."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from augment import apply_mixup_cutmix, build_train_preprocess, mixed_ce
from checkpointing import last_path, load_training_checkpoint, save_training_checkpoint
from paths import DATA_EVAL, IMAGE_ROOT, RUNS_DIR, SPLITS_MAIN
from train_linear_probe import (
    SplitDataset,
    confidence_probs,
    load_split_rows,
    pick_device,
    seen_labels,
    write_predictions,
)


class ResidualAdapter(nn.Module):
    """Bottleneck residual adapter: x + scale * up(gelu(down(x)))."""

    def __init__(self, dim: int, bottleneck: int = 64):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.up(F.gelu(self.down(x)))


class HierarchicalAdapters(nn.Module):
    """Shared frozen backbone with super → sub residual adapters."""

    def __init__(self, backbone, feature_dim: int, n_super: int, n_sub: int, bottleneck: int = 64):
        super().__init__()
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.super_adapter = ResidualAdapter(feature_dim, bottleneck)
        self.sub_adapter = ResidualAdapter(feature_dim, bottleneck)
        self.super_to_sub = nn.Linear(feature_dim, feature_dim)
        self.super_head = nn.Linear(feature_dim, n_super)
        self.sub_head = nn.Linear(feature_dim, n_sub)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.backbone.encode_image(images)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def forward(self, images: torch.Tensor):
        features = self.encode(images)
        super_feat = self.super_adapter(features)
        super_logits = self.super_head(super_feat)
        sub_in = features + self.super_to_sub(super_feat)
        sub_feat = self.sub_adapter(sub_in)
        sub_logits = self.sub_head(sub_feat)
        return super_logits, sub_logits, features


def build_sub_to_super(
    fit_rows: list[dict],
    super_seen: list[str],
    sub_seen: list[str],
) -> torch.Tensor:
    """Return LongTensor [n_sub] with superclass index for each subclass."""
    mapping = {}
    for row in fit_rows:
        mapping[row["sub_label"]] = row["super_label"]
    missing = [name for name in sub_seen if name not in mapping]
    if missing:
        raise ValueError(f"Missing superclass for subclasses: {missing[:5]}")
    return torch.tensor(
        [super_seen.index(mapping[name]) for name in sub_seen],
        dtype=torch.long,
    )


def hierarchy_loss(
    super_logits: torch.Tensor,
    sub_logits: torch.Tensor,
    sub_to_super: torch.Tensor,
) -> torch.Tensor:
    """Match superclass probs to summed subclass probs within each coarse group."""
    p_super = F.softmax(super_logits, dim=-1)
    p_sub = F.softmax(sub_logits, dim=-1)
    n_super = p_super.size(-1)
    agg = []
    for super_idx in range(n_super):
        mask = sub_to_super == super_idx
        if not bool(mask.any()):
            agg.append(torch.zeros(p_sub.size(0), device=p_sub.device))
        else:
            agg.append(p_sub[:, mask].sum(dim=-1))
    p_agg = torch.stack(agg, dim=-1).clamp_min(1e-8)
    p_agg = p_agg / p_agg.sum(dim=-1, keepdim=True)
    return F.kl_div(p_agg.log(), p_super, reduction="batchmean")


def trainable_params(model: HierarchicalAdapters):
    return [
        param
        for name, param in model.named_parameters()
        if param.requires_grad and not name.startswith("backbone.")
    ]


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    sub_to_super,
    lambda_hier: float,
    *,
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
    use_mix: bool,
):
    model.train()
    model.backbone.eval()
    total_loss = 0.0
    total = 0
    sub_to_super = sub_to_super.to(device)
    for images, super_y, sub_y, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        super_y = super_y.to(device)
        sub_y = sub_y.to(device)
        if use_mix:
            mixed = apply_mixup_cutmix(
                images,
                super_y,
                sub_y,
                mixup_alpha=mixup_alpha,
                cutmix_alpha=cutmix_alpha,
                mix_prob=mix_prob,
            )
            images = mixed.images
            super_logits, sub_logits, _ = model(images)
            loss = mixed_ce(
                criterion, super_logits, mixed.super_a, mixed.super_b, mixed.lam
            ) + mixed_ce(criterion, sub_logits, mixed.sub_a, mixed.sub_b, mixed.lam)
        else:
            super_logits, sub_logits, _ = model(images)
            loss = criterion(super_logits, super_y) + criterion(sub_logits, sub_y)
        if lambda_hier > 0:
            loss = loss + lambda_hier * hierarchy_loss(super_logits, sub_logits, sub_to_super)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return total_loss / max(total, 1)


def score_report(splits_dir: Path, pred_path: Path, split: str) -> dict:
    result = subprocess.run(
        [sys.executable, str(DATA_EVAL), "score", str(splits_dir), str(pred_path), "--split", split],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def run_variant(args, lambda_hier: float, tag: str) -> dict:
    device = pick_device()
    labels = json.loads((args.splits_dir / "labels.json").read_text())
    super_seen, sub_seen = seen_labels(labels)
    fit_rows = [
        row
        for row in load_split_rows(args.splits_dir / "splits.csv", "fit")
        if row["super_label"] != "novel" and row["sub_label"] != "novel"
    ]
    val_rows = load_split_rows(args.splits_dir / "splits.csv", "val")
    sub_to_super = build_sub_to_super(fit_rows, super_seen, sub_seen)

    backbone, _, eval_preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained
    )
    backbone = backbone.to(device)
    train_preprocess = build_train_preprocess(
        eval_preprocess,
        hflip=not args.no_hflip,
        randaugment_magnitude=args.randaugment,
    )
    model = HierarchicalAdapters(
        backbone,
        backbone.visual.output_dim,
        len(super_seen),
        len(sub_seen),
        bottleneck=args.bottleneck,
    ).to(device)

    super_to_idx = {name: i for i, name in enumerate(super_seen)}
    sub_to_idx = {name: i for i, name in enumerate(sub_seen)}
    train_loader = DataLoader(
        SplitDataset(fit_rows, args.image_root, train_preprocess, super_to_idx, sub_to_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        SplitDataset(
            [
                {
                    **row,
                    "super_label": row["super_label"] if row["super_label"] != "novel" else super_seen[0],
                    "sub_label": row["sub_label"] if row["sub_label"] != "novel" else sub_seen[0],
                }
                for row in val_rows
            ],
            args.image_root,
            eval_preprocess,
            super_to_idx,
            sub_to_idx,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        trainable_params(model),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    output_dir = args.output_dir / tag
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    start_epoch = 1
    ckpt_path = last_path(output_dir)
    if args.resume and ckpt_path.exists():
        ckpt = load_training_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"[{tag}] resumed from {ckpt_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        use_mix = epoch <= args.epochs - args.mixup_off_epochs
        loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            sub_to_super,
            lambda_hier,
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            mix_prob=args.mix_prob,
            use_mix=use_mix,
        )
        history.append({"epoch": epoch, "train_loss": loss, "mixup": use_mix})
        print(f"[{tag}] epoch {epoch}: train_loss={loss:.4f} mixup={use_mix}")
        state_dict = {
            key: value
            for key, value in model.state_dict().items()
            if not key.startswith("backbone.")
        }
        save_training_checkpoint(
            ckpt_path,
            {
                "epoch": epoch,
                "tag": tag,
                "lambda_hier": lambda_hier,
                "model": args.model,
                "pretrained": args.pretrained,
                "bottleneck": args.bottleneck,
                "super_seen": super_seen,
                "sub_seen": sub_seen,
                "tau": args.tau,
                "state_dict": state_dict,
                "optimizer": optimizer.state_dict(),
                "history": history,
            },
        )

    torch.save(
        {
            "tag": tag,
            "lambda_hier": lambda_hier,
            "model": args.model,
            "pretrained": args.pretrained,
            "bottleneck": args.bottleneck,
            "super_seen": super_seen,
            "sub_seen": sub_seen,
            "tau": args.tau,
            "state_dict": {
                key: value
                for key, value in model.state_dict().items()
                if not key.startswith("backbone.")
            },
            "history": history,
        },
        output_dir / "v1.pt",
    )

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
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "v1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup", type=float, default=0.2)
    parser.add_argument("--cutmix", type=float, default=1.0)
    parser.add_argument("--mix-prob", type=float, default=0.5)
    parser.add_argument("--mixup-off-epochs", type=int, default=3)
    parser.add_argument("--randaugment", type=int, default=9)
    parser.add_argument("--no-hflip", action="store_true")
    parser.add_argument("--lambda-hier", type=float, default=0.5)
    parser.add_argument("--bottleneck", type=int, default=64)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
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
