"""Frozen CLIP backbone + linear heads for coarse and fine labels."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import open_clip
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from checkpointing import last_path, load_training_checkpoint, save_training_checkpoint
from paths import IMAGE_ROOT, RUNS_DIR, SPLITS_MAIN


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_split_rows(splits_csv: Path, split: str) -> list[dict]:
    with splits_csv.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split]
    if not rows:
        raise ValueError(f"No rows for split={split} in {splits_csv}")
    return rows


class SplitDataset(Dataset):
    def __init__(self, rows, image_root: Path, preprocess, super_to_idx, sub_to_idx):
        self.rows = rows
        self.image_root = image_root
        self.preprocess = preprocess
        self.super_to_idx = super_to_idx
        self.sub_to_idx = sub_to_idx

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.image_root / row["image_path"]).convert("RGB")
        image = self.preprocess(image)
        return (
            image,
            self.super_to_idx[row["super_label"]],
            self.sub_to_idx[row["sub_label"]],
            row["image_path"],
        )


class LinearProbe(nn.Module):
    def __init__(self, backbone, feature_dim: int, n_super: int, n_sub: int):
        super().__init__()
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.super_head = nn.Linear(feature_dim, n_super)
        self.sub_head = nn.Linear(feature_dim, n_sub)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.backbone.encode_image(images)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def forward(self, images: torch.Tensor):
        features = self.encode(images)
        return self.super_head(features), self.sub_head(features), features


def seen_labels(labels: dict) -> tuple[list[str], list[str]]:
    super_seen = [name for name in labels["super"] if name != "novel"]
    sub_seen = [name for name in labels["sub"] if name != "novel"]
    return super_seen, sub_seen


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    model.backbone.eval()
    total_loss = 0.0
    total = 0
    for images, super_y, sub_y, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        super_y = super_y.to(device)
        sub_y = sub_y.to(device)
        super_logits, sub_logits, _ = model(images)
        loss = criterion(super_logits, super_y) + criterion(sub_logits, sub_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return total_loss / max(total, 1)


@torch.no_grad()
def confidence_probs(logits: torch.Tensor, tau: float) -> torch.Tensor:
    """Softmax over seen classes; if max prob < tau, put mass on novel."""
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
        for images, _, _, image_paths in tqdm(loader, desc="predict", leave=False):
            images = images.to(device)
            super_logits, sub_logits, _ = model(images)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_MAIN)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "linear_probe")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tau", type=float, default=0.5, help="Confidence threshold for novel")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from output-dir/checkpoint_last.pt if present",
    )
    args = parser.parse_args()

    device = pick_device()
    labels = json.loads((args.splits_dir / "labels.json").read_text())
    super_seen, sub_seen = seen_labels(labels)
    if labels["super"] != super_seen + ["novel"] or labels["sub"] != sub_seen + ["novel"]:
        raise ValueError("Expected labels.json to list seen classes then novel")

    fit_rows = [
        row for row in load_split_rows(args.splits_dir / "splits.csv", "fit")
        if row["super_label"] != "novel" and row["sub_label"] != "novel"
    ]
    val_rows = load_split_rows(args.splits_dir / "splits.csv", "val")

    backbone, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained
    )
    backbone = backbone.to(device)
    feature_dim = backbone.visual.output_dim
    model = LinearProbe(backbone, feature_dim, len(super_seen), len(sub_seen)).to(device)

    super_to_idx = {name: i for i, name in enumerate(super_seen)}
    sub_to_idx = {name: i for i, name in enumerate(sub_seen)}
    train_loader = DataLoader(
        SplitDataset(fit_rows, args.image_root, preprocess, super_to_idx, sub_to_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    # Reuse index maps for val images that are novel: heads only see seen classes.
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
            preprocess,
            super_to_idx,
            sub_to_idx,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        list(model.super_head.parameters()) + list(model.sub_head.parameters()),
        lr=args.lr,
    )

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
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        history.append({"epoch": epoch, "train_loss": loss})
        print(f"epoch {epoch}: train_loss={loss:.4f}")
        save_training_checkpoint(
            ckpt_path,
            {
                "epoch": epoch,
                "model": args.model,
                "pretrained": args.pretrained,
                "super_seen": super_seen,
                "sub_seen": sub_seen,
                "tau": args.tau,
                "super_head": model.super_head.state_dict(),
                "sub_head": model.sub_head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
            },
        )

    checkpoint = {
        "model": args.model,
        "pretrained": args.pretrained,
        "super_seen": super_seen,
        "sub_seen": sub_seen,
        "tau": args.tau,
        "super_head": model.super_head.state_dict(),
        "sub_head": model.sub_head.state_dict(),
        "history": history,
    }
    torch.save(checkpoint, args.output_dir / "linear_probe.pt")

    pred_path = args.output_dir / "predictions_val.jsonl"
    write_predictions(model, val_loader, device, labels, pred_path, args.tau)
    print(f"wrote {pred_path}")
    print(
        "score with:\n"
        f"  python src/data_eval.py score {args.splits_dir} {pred_path} --split val"
    )


if __name__ == "__main__":
    main()
