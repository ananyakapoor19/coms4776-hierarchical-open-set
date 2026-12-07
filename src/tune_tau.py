"""Sweep confidence thresholds on cal, then score locked val."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import open_clip
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from paths import DATA_EVAL, IMAGE_ROOT, RUNS_DIR, SPLITS_MAIN
from train_linear_probe import (
    LinearProbe,
    SplitDataset,
    confidence_probs,
    load_split_rows,
    pick_device,
    seen_labels,
)


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    rows = []
    for images, _, _, image_paths in tqdm(loader, desc="encode", leave=False):
        images = images.to(device)
        super_logits, sub_logits, _ = model(images)
        for image_path, s_logit, f_logit in zip(image_paths, super_logits, sub_logits):
            rows.append(
                {
                    "image_path": image_path,
                    "super_logits": s_logit.detach().cpu(),
                    "sub_logits": f_logit.detach().cpu(),
                }
            )
    return rows


def write_preds(path: Path, labels: dict, logit_rows: list[dict], tau: float):
    with path.open("w") as stream:
        stream.write(json.dumps({"labels": labels}) + "\n")
        for row in logit_rows:
            s_prob = confidence_probs(row["super_logits"].unsqueeze(0), tau)[0]
            f_prob = confidence_probs(row["sub_logits"].unsqueeze(0), tau)[0]
            stream.write(
                json.dumps(
                    {
                        "image_path": row["image_path"],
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


def objective(report: dict) -> float:
    # Lower CE is better; prefer settings that don't collapse seen or novel.
    return report["super"]["cross_entropy"] + report["sub"]["cross_entropy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "linear_probe" / "linear_probe.pt")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_MAIN)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "linear_probe")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--taus",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    )
    args = parser.parse_args()

    device = pick_device()
    labels = json.loads((args.splits_dir / "labels.json").read_text())
    super_seen, sub_seen = seen_labels(labels)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    backbone, _, preprocess = open_clip.create_model_and_transforms(
        ckpt["model"], pretrained=ckpt["pretrained"]
    )
    backbone = backbone.to(device)
    model = LinearProbe(
        backbone,
        backbone.visual.output_dim,
        len(super_seen),
        len(sub_seen),
    ).to(device)
    model.super_head.load_state_dict(ckpt["super_head"])
    model.sub_head.load_state_dict(ckpt["sub_head"])

    super_to_idx = {name: i for i, name in enumerate(super_seen)}
    sub_to_idx = {name: i for i, name in enumerate(sub_seen)}

    def loader_for(split: str) -> DataLoader:
        rows = load_split_rows(args.splits_dir / "splits.csv", split)
        mapped = [
            {
                **row,
                "super_label": row["super_label"] if row["super_label"] != "novel" else super_seen[0],
                "sub_label": row["sub_label"] if row["sub_label"] != "novel" else sub_seen[0],
            }
            for row in rows
        ]
        return DataLoader(
            SplitDataset(mapped, args.image_root, preprocess, super_to_idx, sub_to_idx),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )

    cal_logits = collect_logits(model, loader_for("cal"), device)
    sweep = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for tau in args.taus:
            pred_path = tmp_path / f"cal_tau_{tau:.2f}.jsonl"
            write_preds(pred_path, labels, cal_logits, tau)
            report = score_report(args.splits_dir, pred_path, "cal")
            row = {
                "tau": tau,
                "objective": objective(report),
                "super_ce": report["super"]["cross_entropy"],
                "sub_ce": report["sub"]["cross_entropy"],
                "super_acc": report["super"]["accuracy"],
                "sub_acc": report["sub"]["accuracy"],
                "sub_seen_acc": report["sub"]["seen"]["accuracy"],
                "sub_novel_acc": report["sub"]["novel"]["accuracy"],
            }
            sweep.append(row)
            print(
                f"tau={tau:.2f}  obj={row['objective']:.3f}  "
                f"super_ce={row['super_ce']:.3f}  sub_ce={row['sub_ce']:.3f}  "
                f"sub_seen={row['sub_seen_acc']}  sub_novel={row['sub_novel_acc']}"
            )

    best = min(sweep, key=lambda row: row["objective"])
    print(f"\nbest on cal: tau={best['tau']:.2f} objective={best['objective']:.3f}")

    val_logits = collect_logits(model, loader_for("val"), device)
    val_pred = args.output_dir / f"predictions_val_tau_{best['tau']:.2f}.jsonl"
    write_preds(val_pred, labels, val_logits, best["tau"])
    val_report = score_report(args.splits_dir, val_pred, "val")
    summary = {"best_tau": best["tau"], "cal_sweep": sweep, "val": val_report}
    (args.output_dir / "tau_sweep.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(val_report, indent=2))
    print(f"wrote {val_pred}")
    print(f"wrote {args.output_dir / 'tau_sweep.json'}")


if __name__ == "__main__":
    main()
