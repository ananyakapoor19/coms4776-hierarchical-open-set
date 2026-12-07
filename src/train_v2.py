"""Model V2: decoupled dual-encoder (CLIP super + ConvNeXt sub cosine head)."""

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
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Small_Weights, convnext_small
from tqdm import tqdm

from checkpointing import last_path, load_training_checkpoint, save_training_checkpoint
from paths import DATA_EVAL, IMAGE_ROOT, RUNS_DIR, SPLITS_MAIN
from train_linear_probe import load_split_rows, pick_device, seen_labels
from train_v1 import build_sub_to_super, hierarchy_loss


class DualImageDataset(Dataset):
    def __init__(self, rows, image_root, clip_preprocess, cnn_preprocess, super_to_idx, sub_to_idx):
        self.rows = rows
        self.image_root = image_root
        self.clip_preprocess = clip_preprocess
        self.cnn_preprocess = cnn_preprocess
        self.super_to_idx = super_to_idx
        self.sub_to_idx = sub_to_idx

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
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
    def __init__(self, dim: int, n_classes: int, scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        w = F.normalize(self.weight, dim=-1)
        return self.scale * x @ w.t()


class DualEncoder(nn.Module):
    def __init__(self, clip_backbone, cnn_backbone, cnn_dim: int, n_super: int, n_sub: int):
        super().__init__()
        self.clip_backbone = clip_backbone
        self.cnn_backbone = cnn_backbone
        for param in self.clip_backbone.parameters():
            param.requires_grad = False
        for param in self.cnn_backbone.parameters():
            param.requires_grad = False
        self.super_head = nn.Linear(clip_backbone.visual.output_dim, n_super)
        self.sub_head = CosineHead(cnn_dim, n_sub)

    def encode_clip(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.clip_backbone.encode_image(images)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def encode_cnn(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.cnn_backbone(images)
        return features

    def forward(self, clip_images: torch.Tensor, cnn_images: torch.Tensor):
        clip_feat = self.encode_clip(clip_images)
        cnn_feat = self.encode_cnn(cnn_images)
        return self.super_head(clip_feat), self.sub_head(cnn_feat), cnn_feat


def build_cnn_backbone():
    weights = ConvNeXt_Small_Weights.DEFAULT
    backbone = convnext_small(weights=weights)
    # classifier is LayerNorm2d -> Flatten -> Linear; keep norm+flatten for features
    feature_dim = backbone.classifier[2].in_features
    backbone.classifier = nn.Sequential(
        backbone.classifier[0],
        backbone.classifier[1],
    )
    preprocess = weights.transforms()
    return backbone, feature_dim, preprocess


def score_report(splits_dir: Path, pred_path: Path, split: str) -> dict:
    result = subprocess.run(
        [sys.executable, str(DATA_EVAL), "score", str(splits_dir), str(pred_path), "--split", split],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def confidence_probs(logits: torch.Tensor, tau: float) -> torch.Tensor:
    seen = torch.softmax(logits, dim=-1)
    max_prob, _ = seen.max(dim=-1)
    novel = (max_prob < tau).float().unsqueeze(-1)
    seen = seen * (1.0 - novel)
    return torch.cat([seen, novel], dim=-1)


@torch.no_grad()
def write_predictions(model, loader, device, labels, path: Path, tau: float):
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        stream.write(json.dumps({"labels": labels}) + "\n")
        for clip_images, cnn_images, _, _, image_paths in tqdm(loader, desc="predict", leave=False):
            clip_images = clip_images.to(device)
            cnn_images = cnn_images.to(device)
            super_logits, sub_logits, _ = model(clip_images, cnn_images)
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


def train_one_epoch(model, loader, criterion, optimizer, device, sub_to_super, lambda_hier):
    model.train()
    model.clip_backbone.eval()
    model.cnn_backbone.eval()
    total_loss = 0.0
    total = 0
    for clip_images, cnn_images, super_y, sub_y, _ in tqdm(loader, desc="train", leave=False):
        clip_images = clip_images.to(device)
        cnn_images = cnn_images.to(device)
        super_y = super_y.to(device)
        sub_y = sub_y.to(device)
        super_logits, sub_logits, _ = model(clip_images, cnn_images)
        loss = criterion(super_logits, super_y) + criterion(sub_logits, sub_y)
        if lambda_hier > 0:
            loss = loss + lambda_hier * hierarchy_loss(
                super_logits, sub_logits, sub_to_super.to(device)
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * clip_images.size(0)
        total += clip_images.size(0)
    return total_loss / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_MAIN)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "v2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-hier", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--clip-model", default="ViT-B-32")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from output-dir/checkpoint_last.pt if present",
    )
    args = parser.parse_args()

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

    clip_backbone, _, clip_preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained
    )
    clip_backbone = clip_backbone.to(device)
    cnn_backbone, cnn_dim, cnn_preprocess = build_cnn_backbone()
    cnn_backbone = cnn_backbone.to(device)

    model = DualEncoder(
        clip_backbone, cnn_backbone, cnn_dim, len(super_seen), len(sub_seen)
    ).to(device)

    super_to_idx = {name: i for i, name in enumerate(super_seen)}
    sub_to_idx = {name: i for i, name in enumerate(sub_seen)}
    train_loader = DataLoader(
        DualImageDataset(fit_rows, args.image_root, clip_preprocess, cnn_preprocess, super_to_idx, sub_to_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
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
            val_mapped, args.image_root, clip_preprocess, cnn_preprocess, super_to_idx, sub_to_idx
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    criterion = nn.CrossEntropyLoss()
    trainable = list(model.super_head.parameters()) + list(model.sub_head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    start_epoch = 1
    ckpt_path = last_path(args.output_dir)
    if args.resume and ckpt_path.exists():
        ckpt = load_training_checkpoint(ckpt_path, map_location=device)
        model.super_head.load_state_dict(ckpt["super_head"])
        model.sub_head.load_state_dict(ckpt["sub_head"])
        optimizer.load_state_dict(ckpt["optimizer"])
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, sub_to_super, args.lambda_hier
        )
        history.append({"epoch": epoch, "train_loss": loss})
        print(f"epoch {epoch}: train_loss={loss:.4f}")
        save_training_checkpoint(
            ckpt_path,
            {
                "epoch": epoch,
                "model": "v2_dual_encoder",
                "clip_model": args.clip_model,
                "clip_pretrained": args.clip_pretrained,
                "super_seen": super_seen,
                "sub_seen": sub_seen,
                "lambda_hier": args.lambda_hier,
                "tau": args.tau,
                "super_head": model.super_head.state_dict(),
                "sub_head": model.sub_head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
            },
        )

    torch.save(
        {
            "model": "v2_dual_encoder",
            "clip_model": args.clip_model,
            "clip_pretrained": args.clip_pretrained,
            "super_seen": super_seen,
            "sub_seen": sub_seen,
            "lambda_hier": args.lambda_hier,
            "tau": args.tau,
            "super_head": model.super_head.state_dict(),
            "sub_head": model.sub_head.state_dict(),
            "history": history,
        },
        args.output_dir / "v2.pt",
    )

    pred_path = args.output_dir / f"predictions_val_tau_{args.tau:.2f}.jsonl"
    write_predictions(model, val_loader, device, labels, pred_path, args.tau)
    report = score_report(args.splits_dir, pred_path, "val")
    (args.output_dir / "val_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
