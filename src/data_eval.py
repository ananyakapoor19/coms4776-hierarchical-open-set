"""Generate open-set splits and score coarse and fine predictions."""

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from paths import DATA_DIR

NOVEL = "novel"
SUPERCLASSES = ("bird", "dog", "reptile")


def load_mapping(path):
    rows = list(csv.DictReader(path.open(newline="")))
    by_index = {int(row["index"]): row["class"] for row in rows}
    if sorted(by_index) != list(range(len(by_index))):
        raise ValueError(f"Mapping indices must be contiguous from 0: {path}")
    return [by_index[i] for i in range(len(by_index))]


def load_annotations(path, super_names, sub_names):
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            super_index = int(row["superclass_index"])
            sub_index = int(row["subclass_index"])
            if super_names[super_index] == NOVEL or sub_names[sub_index] == NOVEL:
                raise ValueError(f"Training row uses novel label: {row['image']}")
            rows.append({
                "image_path": row["image"],
                "superclass_index": super_index,
                "subclass_index": sub_index,
                "super_name": super_names[super_index],
                "sub_name": sub_names[sub_index],
            })
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def make_splits(annotations, output, seed, held_out_superclass, super_names, sub_names):
    rng = random.Random(seed)
    by_subclass = defaultdict(list)
    for row in annotations:
        by_subclass[row["subclass_index"]].append(row)

    groups_by_super = defaultdict(list)
    for sub_index, images in by_subclass.items():
        super_index = images[0]["superclass_index"]
        groups_by_super[super_index].append((sub_index, list(images)))

    rows = []
    kept_sub_indices = []
    for super_index in sorted(groups_by_super):
        coarse = super_names[super_index]
        groups = groups_by_super[super_index]
        rng.shuffle(groups)
        if coarse != held_out_superclass and len(groups) < 3:
            raise ValueError(f"{coarse} needs at least three subclasses")
        held_out = max(1, min(round(len(groups) * 0.15), (len(groups) - 1) // 2))
        for index, (sub_index, images) in enumerate(groups):
            rng.shuffle(images)
            original = sub_names[sub_index]
            if coarse == held_out_superclass:
                midpoint = len(images) // 2
                assignments = [("cal", images[:midpoint]), ("val", images[midpoint:])]
                coarse_label, fine_label = NOVEL, NOVEL
            elif index < 2 * held_out:
                assignments = [("cal" if index < held_out else "val", images)]
                coarse_label, fine_label = coarse, NOVEL
            else:
                kept_sub_indices.append(sub_index)
                reserve = min(len(images) // 3, max(1, round(len(images) * 0.10)))
                assignments = [
                    ("cal", images[:reserve]),
                    ("val", images[reserve:2 * reserve]),
                    ("fit", images[2 * reserve:]),
                ]
                coarse_label, fine_label = coarse, original
            for split, subset in assignments:
                for image in subset:
                    rows.append({
                        "image_path": image["image_path"],
                        "split": split,
                        "super_label": coarse_label,
                        "sub_label": fine_label,
                        "original_superclass": coarse,
                        "original_subclass": original,
                        "superclass_index": image["superclass_index"],
                        "subclass_index": image["subclass_index"],
                    })

    if held_out_superclass and not any(
        row["split"] == "cal" and row["super_label"] == NOVEL for row in rows
    ):
        raise ValueError("Held-out superclass needs calibration images")
    if not any(row["split"] == "fit" for row in rows):
        raise ValueError("Split produced no training images")

    kept_sub_indices = sorted(set(kept_sub_indices))
    labels = {
        "super": [name for name in super_names if name != held_out_superclass],
        "sub": [sub_names[i] for i in kept_sub_indices] + [NOVEL],
    }
    if NOVEL not in labels["super"]:
        labels["super"] = list(labels["super"]) + [NOVEL]

    output.mkdir(parents=True, exist_ok=True)
    with (output / "splits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    meta = {
        "seed": seed,
        "held_out_superclass": held_out_superclass,
        "n_fit_subclasses": len(kept_sub_indices),
        "fit_subclass_indices": kept_sub_indices,
        "official_super": super_names,
        "official_sub": sub_names,
    }
    (output / "split_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for split in ("fit", "cal", "val"):
        subset = [row for row in rows if row["split"] == split]
        count = len({row["original_subclass"] for row in subset})
        novel_sub = sum(row["sub_label"] == NOVEL for row in subset)
        novel_super = sum(row["super_label"] == NOVEL for row in subset)
        print(
            f"{split}: {len(subset)} images, {count} original subclasses, "
            f"{novel_sub} novel-sub labels, {novel_super} novel-super labels"
        )
    fit_subs = {row["original_subclass"] for row in rows if row["split"] == "fit"}
    held = {
        row["original_subclass"]
        for row in rows
        if row["split"] != "fit" and row["sub_label"] == NOVEL
    }
    leak = fit_subs & held
    if leak:
        raise ValueError(f"Held-out subclasses leaked into fit: {sorted(leak)[:5]}")
    print(f"audit: fit subclasses={len(fit_subs)}, held-out novel subclasses={len(held)}")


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


def write_dummy_predictions(directory, predictions_path, split):
    labels = json.loads((directory / "labels.json").read_text())
    with (directory / "splits.csv").open(newline="") as stream:
        images = [row["image_path"] for row in csv.DictReader(stream) if row["split"] == split]
    if not images:
        raise ValueError(f"No images for {split}")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w") as stream:
        stream.write(json.dumps({"labels": labels}) + "\n")
        for image in images:
            row = {"image_path": image}
            for task, classes in labels.items():
                probs = [1.0 / len(classes)] * len(classes)
                row[task] = probs
            stream.write(json.dumps(row) + "\n")
    print(f"wrote {len(images)} uniform predictions to {predictions_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    split = commands.add_parser("split")
    split.add_argument("--annotations", type=Path, default=DATA_DIR / "train_data.csv")
    split.add_argument("--super-map", type=Path, default=DATA_DIR / "superclass_mapping.csv")
    split.add_argument("--sub-map", type=Path, default=DATA_DIR / "subclass_mapping.csv")
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=4776)
    split.add_argument("--hold-out-superclass", choices=SUPERCLASSES)

    evaluate = commands.add_parser("score")
    evaluate.add_argument("directory", type=Path)
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--split", choices=("cal", "val"), default="val")

    dummy = commands.add_parser("dummy-preds")
    dummy.add_argument("directory", type=Path)
    dummy.add_argument("predictions", type=Path)
    dummy.add_argument("--split", choices=("cal", "val"), default="val")

    args = parser.parse_args()
    try:
        if args.command == "split":
            super_names = load_mapping(args.super_map)
            sub_names = load_mapping(args.sub_map)
            annotations = load_annotations(args.annotations, super_names, sub_names)
            make_splits(
                annotations,
                args.output,
                args.seed,
                args.hold_out_superclass,
                super_names,
                sub_names,
            )
        elif args.command == "score":
            score(args.directory, args.predictions, args.split)
        else:
            write_dummy_predictions(args.directory, args.predictions, args.split)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
