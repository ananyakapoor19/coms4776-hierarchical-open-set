"""Standalone Colab cell script: run aligned 87-class test inference without retraining."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def setup_colab_workspace() -> Path:
    from google.colab import drive

    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")

    drive_backup = Path("/content/drive/MyDrive/coms4776_backup")
    local_work = Path("/content/coms4776-colab-export")

    if (local_work / "src" / "train_v2.py").exists():
        pass
    elif Path("/content/coms4776-colab-export.zip").exists():
        subprocess.run(["unzip", "-q", "-o", "/content/coms4776-colab-export.zip", "-d", "/content"], check=True)
    elif Path("/content/drive/MyDrive/coms4776-colab-export.zip").exists():
        subprocess.run(["unzip", "-q", "-o", "/content/drive/MyDrive/coms4776-colab-export.zip", "-d", "/content"], check=True)
    elif Path("/content/drive/MyDrive/coms4776-colab-export/src/train_v2.py").exists():
        shutil.copytree("/content/drive/MyDrive/coms4776-colab-export", local_work, dirs_exist_ok=True)
    elif Path("/content/coms4776-hierarchical-open-set/src/train_v2.py").exists():
        local_work = Path("/content/coms4776-hierarchical-open-set")
    else:
        raise FileNotFoundError("Could not find coms4776-colab-export in /content/ or Google Drive.")

    os.chdir(local_work)
    src_dir = str(local_work / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    for sub in ("v2_full", "v2_aug", "v2_coarse_bird"):
        dst = local_work / "runs" / sub
        src = drive_backup / "runs" / sub
        if not dst.exists() and src.exists():
            print(f"Restoring runs/{sub} from Drive...")
            shutil.copytree(src, dst, dirs_exist_ok=True)

    if not Path("data/train_images").exists() or not any(Path("data/train_images").glob("*.jpg")):
        subprocess.run("unzip -q -o data/train_images.zip -d data -x '__MACOSX/*'", shell=True, check=True)
    if not Path("data/test_images").exists() or not any(Path("data/test_images").glob("*.jpg")):
        subprocess.run("unzip -q -o data/test_images.zip -d data -x '__MACOSX/*'", shell=True, check=True)

    return drive_backup


def main() -> None:
    drive_backup = setup_colab_workspace()

    from calibrate import (
        NovelCalibrator,
        apply_calibrator,
        collect_outputs,
        couple_hierarchy,
        energy_score,
        fit_pca,
        load_model,
        residual_norm,
    )
    from data_eval import NOVEL, load_annotations, load_mapping
    from paths import DATA_DIR, IMAGE_ROOT
    from train_linear_probe import SplitDataset, load_split_rows, pick_device, seen_labels
    from train_v2 import DualImageDataset

    class TestImageDataset(Dataset):
        def __init__(self, image_paths: list[Path], preprocess, is_dual: bool):
            self.image_paths = image_paths
            self.preprocess = preprocess
            self.is_dual = is_dual

        def __len__(self) -> int:
            return len(self.image_paths)

        def __getitem__(self, index: int):
            path = self.image_paths[index]
            image = Image.open(path).convert("RGB")
            if self.is_dual:
                clip_p, cnn_p = self.preprocess
                return clip_p(image), cnn_p(image), 0, 0, path.name
            return self.preprocess(image), 0, 0, path.name

    def prepare_full_split(output_dir: Path) -> None:
        super_names = load_mapping(DATA_DIR / "superclass_mapping.csv")
        sub_names = load_mapping(DATA_DIR / "subclass_mapping.csv")
        annotations = load_annotations(DATA_DIR / "train_data.csv", super_names, sub_names)
        super_seen = [name for name in super_names if name != NOVEL]
        sub_seen = [name for name in sub_names if name != NOVEL]
        labels = {"super": super_seen + [NOVEL], "sub": sub_seen + [NOVEL]}
        rows = [
            {
                "image_path": item["image_path"],
                "split": "fit",
                "super_label": item["super_name"],
                "sub_label": item["sub_name"],
                "original_superclass": item["super_name"],
                "original_subclass": item["sub_name"],
                "superclass_index": item["superclass_index"],
                "subclass_index": item["subclass_index"],
            }
            for item in annotations
        ]
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "splits.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output_dir / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")

    def load_cal_module(state: dict, buffers: dict, use_residual: bool) -> NovelCalibrator:
        cal = NovelCalibrator(use_residual=use_residual)
        for name, value in buffers.items():
            cal.register_buffer(name, value.cpu())
        cal.load_state_dict(state, strict=False)
        return cal

    def fit_stats(logits: torch.Tensor, features: torch.Tensor, mean: torch.Tensor, components: torch.Tensor):
        energy = energy_score(logits)
        res = residual_norm(features, mean, components)
        max_logit = logits.max(dim=-1).values
        return {
            "e_mean": energy.mean(),
            "e_std": energy.std().clamp_min(1e-6),
            "r_mean": res.mean(),
            "r_std": res.std().clamp_min(1e-6),
            "max_logit_mean": max_logit.mean().clamp_min(1e-6),
        }

    def align_to_source(logits, energy, residual, target_stats, src_stats):
        e_z = (energy - target_stats["e_mean"]) / target_stats["e_std"]
        r_z = (residual - target_stats["r_mean"]) / target_stats["r_std"]
        e_aligned = e_z * src_stats["e_std"] + src_stats["e_mean"]
        r_aligned = r_z * src_stats["r_std"] + src_stats["r_mean"]
        logit_scale = src_stats["max_logit_mean"] / target_stats["max_logit_mean"]
        return logits * logit_scale, e_aligned, r_aligned

    def encode_fit(checkpoint: Path, splits_dir: Path, device: torch.device, batch_size: int = 64, pca_dim: int = 64):
        labels = json.loads((splits_dir / "labels.json").read_text())
        super_seen, sub_seen = seen_labels(labels)
        model, preprocess, _, kind = load_model(checkpoint, device)
        super_to_idx = {name: i for i, name in enumerate(super_seen)}
        sub_to_idx = {name: i for i, name in enumerate(sub_seen)}
        fit_rows = [
            row
            for row in load_split_rows(splits_dir / "splits.csv", "fit")
            if row["super_label"] != NOVEL and row["sub_label"] != NOVEL
        ]
        if kind == "v2":
            clip_p, cnn_p = preprocess
            fit_ds = DualImageDataset(fit_rows, IMAGE_ROOT, clip_p, cnn_p, super_to_idx, sub_to_idx)
        else:
            fit_ds = SplitDataset(fit_rows, IMAGE_ROOT, preprocess, super_to_idx, sub_to_idx)
        fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        fit_out = collect_outputs(model, fit_loader, device, kind=kind)
        super_mean, super_components = fit_pca(fit_out["super_features"], min(pca_dim, fit_out["super_features"].size(1)))
        if kind == "v2":
            sub_mean, sub_components = fit_pca(fit_out["sub_features"], min(pca_dim, fit_out["sub_features"].size(1)))
        else:
            sub_mean, sub_components = super_mean, super_components
        return {
            "labels": labels,
            "model": model,
            "preprocess": preprocess,
            "kind": kind,
            "fit_rows": fit_rows,
            "fit_out": fit_out,
            "super_mean": super_mean,
            "super_components": super_components,
            "sub_mean": sub_mean,
            "sub_components": sub_components,
            "super_stats": fit_stats(fit_out["super_logits"], fit_out["super_features"], super_mean, super_components),
            "sub_stats": fit_stats(fit_out["sub_logits"], fit_out["sub_features"], sub_mean, sub_components),
        }

    full_dir = DATA_DIR / "splits" / "full"
    if not (full_dir / "splits.csv").exists():
        prepare_full_split(full_dir)

    device = pick_device()
    print("Encoding v2_full fit split...")
    target = encode_fit(Path("runs/v2_full/hier/v2.pt"), full_dir, device)
    print("Encoding v2_aug (sub source) fit split...")
    src_sub = encode_fit(Path("runs/v2_aug/hier/v2.pt"), DATA_DIR / "splits" / "main", device)
    print("Encoding v2_coarse_bird (super source) fit split...")
    src_super = encode_fit(Path("runs/v2_coarse_bird/hier/v2.pt"), DATA_DIR / "splits" / "coarse-bird", device)

    sub_cal_ckpt = torch.load("runs/v2_aug/hier/calibrated/energy_pca/calibrator.pt", map_location="cpu", weights_only=False)
    super_cal_ckpt = torch.load("runs/v2_coarse_bird/hier/calibrated/energy_pca/calibrator.pt", map_location="cpu", weights_only=False)
    super_cal = load_cal_module(super_cal_ckpt["super_cal"], super_cal_ckpt["super_buffers"], bool(super_cal_ckpt.get("use_residual", True)))
    sub_cal = load_cal_module(sub_cal_ckpt["sub_cal"], sub_cal_ckpt["sub_buffers"], bool(sub_cal_ckpt.get("use_residual", True)))

    def predict_probs(out):
        res_super = residual_norm(out["super_features"], target["super_mean"], target["super_components"])
        res_sub = residual_norm(out["sub_features"], target["sub_mean"], target["sub_components"])
        e_super = energy_score(out["super_logits"])
        e_sub = energy_score(out["sub_logits"])
        s_logits, e_s, r_s = align_to_source(out["super_logits"], e_super, res_super, target["super_stats"], src_super["super_stats"])
        f_logits, e_f, r_f = align_to_source(out["sub_logits"], e_sub, res_sub, target["sub_stats"], src_sub["sub_stats"])
        s_probs = apply_calibrator(super_cal, s_logits, e_s, r_s)
        f_probs = couple_hierarchy(s_probs, apply_calibrator(sub_cal, f_logits, e_f, r_f))
        return s_probs, f_probs

    labels = target["labels"]
    fit_s_probs, fit_f_probs = predict_probs(target["fit_out"])
    fit_s_preds = fit_s_probs.argmax(dim=-1).tolist()
    fit_f_preds = fit_f_probs.argmax(dim=-1).tolist()
    fit_s_gt = [labels["super"].index(r["super_label"]) for r in target["fit_rows"]]
    fit_f_gt = [labels["sub"].index(r["sub_label"]) for r in target["fit_rows"]]

    test_dir = DATA_DIR / "test_images"
    test_paths = sorted(
        [p for p in test_dir.iterdir() if not p.name.startswith("._") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
    )
    print(f"Encoding {len(test_paths)} test images...")
    test_ds = TestImageDataset(test_paths, target["preprocess"], is_dual=(target["kind"] == "v2"))
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    test_out = collect_outputs(target["model"], test_loader, device, kind=target["kind"])
    super_probs, sub_probs = predict_probs(test_out)

    out_dir = Path("runs/test_submission")
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "test_predictions.jsonl"
    csv_path = out_dir / "test_predictions.csv"

    super_preds = super_probs.argmax(dim=-1).tolist()
    sub_preds = sub_probs.argmax(dim=-1).tolist()
    with jsonl_path.open("w") as j_stream, csv_path.open("w", newline="") as c_stream:
        j_stream.write(json.dumps({"labels": labels}) + "\n")
        writer = csv.writer(c_stream)
        writer.writerow(["image", "superclass_index", "subclass_index"])
        for img_name, s_prob, f_prob, s_idx, f_idx in zip(test_out["image_path"], super_probs, sub_probs, super_preds, sub_preds):
            j_stream.write(json.dumps({"image_path": img_name, "super": [float(x) for x in s_prob.tolist()], "sub": [float(x) for x in f_prob.tolist()]}) + "\n")
            writer.writerow([img_name, int(s_idx), int(f_idx)])

    novel_super_idx = labels["super"].index(NOVEL)
    novel_sub_idx = labels["sub"].index(NOVEL)
    summary = {
        "n_test_images": len(test_paths),
        "fit_super_acc": sum(p == y for p, y in zip(fit_s_preds, fit_s_gt)) / len(fit_s_gt),
        "fit_sub_acc": sum(p == y for p, y in zip(fit_f_preds, fit_f_gt)) / len(fit_f_gt),
        "fit_super_novel_frac": sum(i == novel_super_idx for i in fit_s_preds) / len(fit_s_preds),
        "fit_sub_novel_frac": sum(i == novel_sub_idx for i in fit_f_preds) / len(fit_f_preds),
        "super_novel_pred_frac": sum(i == novel_super_idx for i in super_preds) / len(super_preds),
        "sub_novel_pred_frac": sum(i == novel_sub_idx for i in sub_preds) / len(sub_preds),
        "mean_super_q_nov": float(super_probs[:, -1].mean()),
        "mean_sub_p_nov": float(sub_probs[:, -1].mean()),
        "jsonl_path": str(jsonl_path),
        "csv_path": str(csv_path),
    }
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    out_drive = drive_backup / "test_submission"
    out_drive.mkdir(parents=True, exist_ok=True)
    for f in out_dir.iterdir():
        if f.is_file():
            shutil.copy2(f, out_drive / f.name)

    print("Saved fixed submission to", out_drive)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
