"""Stage 2 open-set calibration: energy + PCA residual novel logit."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from paths import DATA_EVAL, IMAGE_ROOT, SPLITS_MAIN
from train_linear_probe import (
    LinearProbe,
    SplitDataset,
    load_split_rows,
    pick_device,
    seen_labels,
)
from train_v1 import HierarchicalAdapters


def score_report(splits_dir: Path, pred_path: Path, split: str) -> dict:
    result = subprocess.run(
        [sys.executable, str(DATA_EVAL), "score", str(splits_dir), str(pred_path), "--split", split],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def mapped_rows(rows, super_seen, sub_seen):
    return [
        {
            **row,
            "super_label": row["super_label"] if row["super_label"] != "novel" else super_seen[0],
            "sub_label": row["sub_label"] if row["sub_label"] != "novel" else sub_seen[0],
        }
        for row in rows
    ]


@torch.no_grad()
def collect_outputs(model, loader, device):
    model.eval()
    paths, supers, subs, feats = [], [], [], []
    for images, _, _, image_paths in tqdm(loader, desc="encode", leave=False):
        images = images.to(device)
        super_logits, sub_logits, features = model(images)
        paths.extend(image_paths)
        supers.append(super_logits.detach().cpu())
        subs.append(sub_logits.detach().cpu())
        feats.append(features.detach().cpu())
    return {
        "image_path": paths,
        "super_logits": torch.cat(supers),
        "sub_logits": torch.cat(subs),
        "features": torch.cat(feats),
    }


def fit_pca(features: torch.Tensor, n_components: int) -> tuple[torch.Tensor, torch.Tensor]:
    mean = features.mean(dim=0)
    centered = features - mean
    # economy SVD; take top components
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:n_components]
    return mean, components


def residual_norm(features: torch.Tensor, mean: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
    centered = features - mean
    proj = centered @ components.T @ components
    return (centered - proj).norm(dim=-1)


def energy_score(logits: torch.Tensor) -> torch.Tensor:
    # Higher logsumexp => more in-distribution mass; use negative as OOD signal.
    return -torch.logsumexp(logits, dim=-1)


class NovelCalibrator(nn.Module):
    """novel_logit = w_e * energy + w_r * residual + bias; temperature on seen logits."""

    def __init__(self):
        super().__init__()
        self.w_e = nn.Parameter(torch.tensor(1.0))
        self.w_r = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(min=0.05, max=20.0)

    def novel_logit(self, energy: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.w_e * energy + self.w_r * residual + self.bias

    def probs(self, logits: torch.Tensor, energy: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        novel = self.novel_logit(energy, residual).unsqueeze(-1)
        scaled = torch.cat([logits / self.temperature, novel], dim=-1)
        return F.softmax(scaled, dim=-1)


def true_indices(rows: list[dict], names: list[str], key: str) -> torch.Tensor:
    return torch.tensor([names.index(row[key]) for row in rows], dtype=torch.long)


def fit_calibrator(
    logits: torch.Tensor,
    energy: torch.Tensor,
    residual: torch.Tensor,
    targets: torch.Tensor,
    steps: int = 400,
    lr: float = 0.05,
) -> NovelCalibrator:
    calibrator = NovelCalibrator()
    # standardize residual for stable optimization
    res_mean = residual.mean()
    res_std = residual.std().clamp_min(1e-6)
    residual_n = (residual - res_mean) / res_std
    energy_mean = energy.mean()
    energy_std = energy.std().clamp_min(1e-6)
    energy_n = (energy - energy_mean) / energy_std

    opt = torch.optim.Adam(calibrator.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        probs = calibrator.probs(logits, energy_n, residual_n)
        loss = F.nll_loss(probs.clamp_min(1e-15).log(), targets)
        loss.backward()
        opt.step()

    calibrator.register_buffer("res_mean", res_mean)
    calibrator.register_buffer("res_std", res_std)
    calibrator.register_buffer("energy_mean", energy_mean)
    calibrator.register_buffer("energy_std", energy_std)
    return calibrator


@torch.no_grad()
def apply_calibrator(
    calibrator: NovelCalibrator,
    logits: torch.Tensor,
    energy: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    energy_n = (energy - calibrator.energy_mean) / calibrator.energy_std
    residual_n = (residual - calibrator.res_mean) / calibrator.res_std
    return calibrator.probs(logits, energy_n, residual_n)


def couple_hierarchy(super_probs: torch.Tensor, sub_probs: torch.Tensor) -> torch.Tensor:
    """Push super-novel mass into sub-novel; keep rows summing to 1."""
    q_nov = super_probs[:, -1]
    seen = sub_probs[:, :-1] * (1.0 - q_nov).unsqueeze(-1)
    novel = q_nov + sub_probs[:, -1] * (1.0 - q_nov)
    out = torch.cat([seen, novel.unsqueeze(-1)], dim=-1)
    return out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def write_preds(
    path: Path,
    labels: dict,
    image_paths: list[str],
    super_probs: torch.Tensor,
    sub_probs: torch.Tensor,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        stream.write(json.dumps({"labels": labels}) + "\n")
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


def load_model(checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    backbone, _, preprocess = open_clip.create_model_and_transforms(
        ckpt["model"], pretrained=ckpt["pretrained"]
    )
    backbone = backbone.to(device)
    feature_dim = backbone.visual.output_dim
    n_super = len(ckpt["super_seen"])
    n_sub = len(ckpt["sub_seen"])

    if "super_head" in ckpt and "state_dict" not in ckpt:
        model = LinearProbe(backbone, feature_dim, n_super, n_sub).to(device)
        model.super_head.load_state_dict(ckpt["super_head"])
        model.sub_head.load_state_dict(ckpt["sub_head"])
        kind = "linear_probe"
    elif "state_dict" in ckpt:
        model = HierarchicalAdapters(
            backbone,
            feature_dim,
            n_super,
            n_sub,
            bottleneck=ckpt.get("bottleneck", 64),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        kind = "v1"
    else:
        raise ValueError(f"Unrecognized checkpoint format: {checkpoint}")
    return model, preprocess, ckpt, kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_MAIN)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pca-dim", type=int, default=64)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--no-hierarchy-couple", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    labels = json.loads((args.splits_dir / "labels.json").read_text())
    super_seen, sub_seen = seen_labels(labels)
    model, preprocess, ckpt, kind = load_model(args.checkpoint, device)

    super_to_idx = {name: i for i, name in enumerate(super_seen)}
    sub_to_idx = {name: i for i, name in enumerate(sub_seen)}

    def loader_for(split: str) -> tuple[DataLoader, list[dict]]:
        rows = load_split_rows(args.splits_dir / "splits.csv", split)
        loader = DataLoader(
            SplitDataset(
                mapped_rows(rows, super_seen, sub_seen),
                args.image_root,
                preprocess,
                super_to_idx,
                sub_to_idx,
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        return loader, rows

    fit_rows_raw = [
        row
        for row in load_split_rows(args.splits_dir / "splits.csv", "fit")
        if row["super_label"] != "novel" and row["sub_label"] != "novel"
    ]
    fit_loader = DataLoader(
        SplitDataset(fit_rows_raw, args.image_root, preprocess, super_to_idx, sub_to_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    fit_out = collect_outputs(model, fit_loader, device)
    mean, components = fit_pca(fit_out["features"], min(args.pca_dim, fit_out["features"].size(1)))

    cal_loader, cal_rows = loader_for("cal")
    val_loader, val_rows = loader_for("val")
    cal_out = collect_outputs(model, cal_loader, device)
    val_out = collect_outputs(model, val_loader, device)

    cal_res = residual_norm(cal_out["features"], mean, components)
    val_res = residual_norm(val_out["features"], mean, components)
    cal_e_super = energy_score(cal_out["super_logits"])
    cal_e_sub = energy_score(cal_out["sub_logits"])
    val_e_super = energy_score(val_out["super_logits"])
    val_e_sub = energy_score(val_out["sub_logits"])

    super_targets = true_indices(cal_rows, labels["super"], "super_label")
    sub_targets = true_indices(cal_rows, labels["sub"], "sub_label")

    print(f"fitting calibrators for {kind} ...")
    super_cal = fit_calibrator(
        cal_out["super_logits"], cal_e_super, cal_res, super_targets, steps=args.steps
    )
    sub_cal = fit_calibrator(
        cal_out["sub_logits"], cal_e_sub, cal_res, sub_targets, steps=args.steps
    )

    def predict(out, e_super, e_sub, res):
        super_probs = apply_calibrator(super_cal, out["super_logits"], e_super, res)
        sub_probs = apply_calibrator(sub_cal, out["sub_logits"], e_sub, res)
        if not args.no_hierarchy_couple:
            sub_probs = couple_hierarchy(super_probs, sub_probs)
        return super_probs, sub_probs

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cal_super, cal_sub = predict(cal_out, cal_e_super, cal_e_sub, cal_res)
    val_super, val_sub = predict(val_out, val_e_super, val_e_sub, val_res)

    cal_pred = args.output_dir / "predictions_cal_calibrated.jsonl"
    val_pred = args.output_dir / "predictions_val_calibrated.jsonl"
    write_preds(cal_pred, labels, cal_out["image_path"], cal_super, cal_sub)
    write_preds(val_pred, labels, val_out["image_path"], val_super, val_sub)

    cal_report = score_report(args.splits_dir, cal_pred, "cal")
    val_report = score_report(args.splits_dir, val_pred, "val")
    summary = {
        "kind": kind,
        "checkpoint": str(args.checkpoint),
        "pca_dim": args.pca_dim,
        "hierarchy_couple": not args.no_hierarchy_couple,
        "super_temp": float(super_cal.temperature.detach()),
        "sub_temp": float(sub_cal.temperature.detach()),
        "cal": cal_report,
        "val": val_report,
    }
    (args.output_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    torch.save(
        {
            "mean": mean,
            "components": components,
            "super_cal": super_cal.state_dict(),
            "sub_cal": sub_cal.state_dict(),
            "super_buffers": {
                "res_mean": super_cal.res_mean,
                "res_std": super_cal.res_std,
                "energy_mean": super_cal.energy_mean,
                "energy_std": super_cal.energy_std,
            },
            "sub_buffers": {
                "res_mean": sub_cal.res_mean,
                "res_std": sub_cal.res_std,
                "energy_mean": sub_cal.energy_mean,
                "energy_std": sub_cal.energy_std,
            },
        },
        args.output_dir / "calibrator.pt",
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output_dir / 'calibration_summary.json'}")


if __name__ == "__main__":
    main()
