"""Generate open-set splits and score coarse and fine predictions."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

NOVEL = "novel"
SUPERCLASSES = ("bird", "dog", "reptile")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_splits(root, output, seed, held_out_superclass):
    rng = random.Random(seed)
    rows = []
    fine_labels = []
    for coarse in SUPERCLASSES:
        folder = root / coarse
        groups = [
            (sub.name, sorted(p for p in sub.rglob("*")
                              if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES))
            for sub in sorted(folder.iterdir()) if sub.is_dir()
        ]
        groups = [(name, paths) for name, paths in groups if paths]
        if coarse != held_out_superclass and len(groups) < 3:
            raise ValueError(f"{folder} needs at least three nonempty subclass folders")
        if not groups:
            raise ValueError(f"No images under {folder}")
        rng.shuffle(groups)
        held_out = max(1, min(round(len(groups) * 0.15), (len(groups) - 1) // 2))
        for index, (name, paths) in enumerate(groups):
            fine = f"{coarse}/{name}"
            rng.shuffle(paths)
            if coarse == held_out_superclass:
                midpoint = len(paths) // 2
                assignments = [("cal", paths[:midpoint]), ("val", paths[midpoint:])]
                coarse_label, fine_label = NOVEL, NOVEL
            elif index < 2 * held_out:
                assignments = [("cal" if index < held_out else "val", paths)]
                coarse_label, fine_label = coarse, NOVEL
            else:
                fine_labels.append(fine)
                reserve = min(len(paths) // 3, max(1, round(len(paths) * 0.10)))
                assignments = [
                    ("cal", paths[:reserve]),
                    ("val", paths[reserve:2 * reserve]),
                    ("fit", paths[2 * reserve:]),
                ]
                coarse_label, fine_label = coarse, fine
            for split, images in assignments:
                for path in images:
                    rows.append({
                        "image_path": path.relative_to(root).as_posix(),
                        "split": split,
                        "super_label": coarse_label,
                        "sub_label": fine_label,
                        "original_subclass": fine,
                    })
    if held_out_superclass and not any(
        row["split"] == "cal" and row["super_label"] == NOVEL for row in rows
    ):
        raise ValueError("Held-out superclass needs calibration images")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "splits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = {
        "super": [c for c in SUPERCLASSES if c != held_out_superclass] + [NOVEL],
        "sub": sorted(fine_labels) + [NOVEL],
    }
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    for split in ("fit", "cal", "val"):
        subset = [row for row in rows if row["split"] == split]
        count = len({row["original_subclass"] for row in subset})
        print(f"{split}: {len(subset)} images, {count} original subclasses")


def score(directory, predictions_path, split):
    labels = json.loads((directory / "labels.json").read_text())
    with (directory / "splits.csv").open(newline="") as stream:
        truth = {
            row["image_path"]: row for row in csv.DictReader(stream)
            if row["split"] == split
        }
    if not truth:
        raise ValueError(f"No ground truth for {split}")
    predictions = {}
    with predictions_path.open() as stream:
        header = json.loads(next(stream, "{}"))
        if header.get("labels") != labels:
            raise ValueError("Prediction label order differs from labels.json")
        for line in stream:
            row = json.loads(line)
            image = row["image_path"]
            if image in predictions:
                raise ValueError(f"Duplicate prediction for {image}")
            predictions[image] = row
    if predictions.keys() != truth.keys():
        raise ValueError("Prediction image IDs must exactly match the requested split")
    report = {}
    for task, classes in labels.items():
        counts = {"seen": 0, "novel": 0}
        correct = dict.fromkeys(counts, 0)
        loss = 0.0
        for image, row in truth.items():
            probabilities = predictions[image][task]
            if (
                len(probabilities) != len(classes)
                or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities)
                or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6)
            ):
                raise ValueError(f"Invalid {task} probabilities for {image}")
            target = row[f"{task}_label"]
            group = "novel" if target == NOVEL else "seen"
            counts[group] += 1
            index = classes.index(target)
            correct[group] += max(range(len(classes)), key=probabilities.__getitem__) == index
            loss -= math.log(max(probabilities[index], 1e-15))
        report[task] = {
            "cross_entropy": loss / len(truth),
            "accuracy": sum(correct.values()) / len(truth),
            "count": len(truth),
            **{
                group: {
                    "count": count,
                    "accuracy": correct[group] / count if count else None,
                }
                for group, count in counts.items()
            },
        }
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split")
    split.add_argument("root", type=Path)
    split.add_argument("output", type=Path)
    split.add_argument("--seed", type=int, default=4776)
    split.add_argument("--hold-out-superclass", choices=SUPERCLASSES)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("directory", type=Path)
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--split", choices=("cal", "val"), default="val")
    args = parser.parse_args()
    try:
        if args.command == "split":
            make_splits(args.root, args.output, args.seed, args.hold_out_superclass)
        else:
            score(args.directory, args.predictions, args.split)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
