"""Prepare full 87-class training split and run calibrated inference on test_images."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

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
    """Unlabeled test images sorted by filename for competition inference."""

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


def prepare_full_split(
    annotations_path: Path,
    super_map_path: Path,
    sub_map_path: Path,
    output_dir: Path,
) -> None:
    """Create a full-training split with all 87 official subclasses in 'fit'."""
    super_names = load_mapping(super_map_path)
    sub_names = load_mapping(sub_map_path)
    annotations = load_annotations(annotations_path, super_names, sub_names)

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
    print(f"prepared full split in {output_dir}: {len(rows)} fit images, {len(sub_seen)} subclasses")


def _load_calibrator_module(state: dict, buffers: dict, use_residual: bool) -> NovelCalibrator:
    cal = NovelCalibrator(use_residual=use_residual)
    for name, value in buffers.items():
        cal.register_buffer(name, value.cpu())
    cal.load_state_dict(state, strict=False)
    return cal


def _sort_test_images(test_dir: Path) -> list[Path]:
    paths = [
        p
        for p in test_dir.iterdir()
        if not p.name.startswith("._") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not paths:
        raise ValueError(f"No image files found in {test_dir}")
    return sorted(paths, key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name))


def predict_test(args) -> None:
    device = pick_device()
    labels = json.loads((args.splits_dir / "labels.json").read_text())
    super_seen, sub_seen = seen_labels(labels)
    model, preprocess, _, kind = load_model(args.checkpoint, device)

    super_to_idx = {name: i for i, name in enumerate(super_seen)}
    sub_to_idx = {name: i for i, name in enumerate(sub_seen)}
    fit_rows = [
        row
        for row in load_split_rows(args.splits_dir / "splits.csv", "fit")
        if row["super_label"] != NOVEL and row["sub_label"] != NOVEL
    ]

    if kind == "v2":
        clip_p, cnn_p = preprocess
        fit_ds = DualImageDataset(fit_rows, args.image_root, clip_p, cnn_p, super_to_idx, sub_to_idx)
    else:
        fit_ds = SplitDataset(fit_rows, args.image_root, preprocess, super_to_idx, sub_to_idx)
    fit_loader = DataLoader(fit_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    fit_out = collect_outputs(model, fit_loader, device, kind=kind)

    super_mean, super_components = fit_pca(
        fit_out["super_features"], min(args.pca_dim, fit_out["super_features"].size(1))
    )
    if kind == "v2":
        sub_mean, sub_components = fit_pca(
            fit_out["sub_features"], min(args.pca_dim, fit_out["sub_features"].size(1))
        )
    else:
        sub_mean, sub_components = super_mean, super_components

    sub_cal_ckpt = torch.load(args.calibrator, map_location="cpu", weights_only=False)
    super_cal_ckpt = (
        torch.load(args.super_calibrator, map_location="cpu", weights_only=False)
        if args.super_calibrator is not None
        else sub_cal_ckpt
    )

    super_cal = _load_calibrator_module(
        super_cal_ckpt["super_cal"],
        super_cal_ckpt["super_buffers"],
        bool(super_cal_ckpt.get("use_residual", True)),
    )
    sub_cal = _load_calibrator_module(
        sub_cal_ckpt["sub_cal"],
        sub_cal_ckpt["sub_buffers"],
        bool(sub_cal_ckpt.get("use_residual", True)),
    )

    test_paths = _sort_test_images(args.test_dir)
    test_ds = TestImageDataset(test_paths, preprocess, is_dual=(kind == "v2"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_out = collect_outputs(model, test_loader, device, kind=kind)

    res_super = residual_norm(test_out["super_features"], super_mean, super_components)
    res_sub = residual_norm(test_out["sub_features"], sub_mean, sub_components)
    e_super = energy_score(test_out["super_logits"])
    e_sub = energy_score(test_out["sub_logits"])

    super_probs = apply_calibrator(super_cal, test_out["super_logits"], e_super, res_super)
    sub_probs = apply_calibrator(sub_cal, test_out["sub_logits"], e_sub, res_sub)
    if not args.no_hierarchy_couple:
        sub_probs = couple_hierarchy(super_probs, sub_probs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "test_predictions.jsonl"
    csv_path = args.output_dir / "test_predictions.csv"

    super_preds = super_probs.argmax(dim=-1).tolist()
    sub_preds = sub_probs.argmax(dim=-1).tolist()
    with jsonl_path.open("w") as j_stream, csv_path.open("w", newline="") as c_stream:
        j_stream.write(json.dumps({"labels": labels}) + "\n")
        writer = csv.writer(c_stream)
        writer.writerow(["image", "superclass_index", "subclass_index"])
        for img_name, s_prob, f_prob, s_idx, f_idx in zip(
            test_out["image_path"], super_probs, sub_probs, super_preds, sub_preds
        ):
            j_stream.write(
                json.dumps(
                    {
                        "image_path": img_name,
                        "super": [float(x) for x in s_prob.tolist()],
                        "sub": [float(x) for x in f_prob.tolist()],
                    }
                )
                + "\n"
            )
            writer.writerow([img_name, int(s_idx), int(f_idx)])

    novel_super_idx = labels["super"].index(NOVEL)
    novel_sub_idx = labels["sub"].index(NOVEL)
    summary = {
        "n_test_images": len(test_paths),
        "super_novel_pred_frac": sum(i == novel_super_idx for i in super_preds) / len(super_preds),
        "sub_novel_pred_frac": sum(i == novel_sub_idx for i in sub_preds) / len(sub_preds),
        "mean_super_q_nov": float(super_probs[:, -1].mean()),
        "mean_sub_p_nov": float(sub_probs[:, -1].mean()),
        "jsonl_path": str(jsonl_path),
        "csv_path": str(csv_path),
    }
    (args.output_dir / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser("prepare-full")
    prep.add_argument("--annotations", type=Path, default=DATA_DIR / "train_data.csv")
    prep.add_argument("--super-map", type=Path, default=DATA_DIR / "superclass_mapping.csv")
    prep.add_argument("--sub-map", type=Path, default=DATA_DIR / "subclass_mapping.csv")
    prep.add_argument("--output", type=Path, default=DATA_DIR / "splits" / "full")

    pred = subparsers.add_parser("predict")
    pred.add_argument("--checkpoint", type=Path, required=True)
    pred.add_argument("--calibrator", type=Path, required=True, help="Calibrator for sub_cal (e.g., from main)")
    pred.add_argument(
        "--super-calibrator",
        type=Path,
        default=None,
        help="Optional calibrator for super_cal (e.g., from coarse-bird so novel super is calibrated)",
    )
    pred.add_argument("--splits-dir", type=Path, default=DATA_DIR / "splits" / "full")
    pred.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    pred.add_argument("--test-dir", type=Path, default=DATA_DIR / "test_images")
    pred.add_argument("--output-dir", type=Path, required=True)
    pred.add_argument("--batch-size", type=int, default=64)
    pred.add_argument("--pca-dim", type=int, default=64)
    pred.add_argument("--no-hierarchy-couple", action="store_true")

    args = parser.parse_args()
    if args.command == "prepare-full":
        prepare_full_split(args.annotations, args.super_map, args.sub_map, args.output)
    else:
        predict_test(args)


if __name__ == "__main__":
    main()
