# Hierarchical transfer learning for open-set image classification

COMS 4776 competition pipeline: shared open-set splits and a local evaluator.

## Setup for teammates

1. Clone this repo.
2. Download the official dataset from Google Drive:  
   https://drive.google.com/drive/folders/1pu04H7-4pCamLKD3MyeybogXIZ2uZcgx?usp=sharing
3. Place `train_images.zip` and `test_images.zip` in the repo root, then unzip:

```sh
unzip -o train_images.zip
unzip -o test_images.zip
```

You should get `train_images/` and `test_images/` next to `train_data.csv`.  
Labels, mappings, and the locked splits are already in the repo — only the image zips are Drive-only.

## Competition encoding

Official label order (from the released mappings):

- Super: `bird`, `dog`, `reptile`, `novel` (indices 0–3)
- Sub: 87 training subclasses (indices 0–86) plus `novel` (index 87)

Training files:

- `train_data.csv` — image id, superclass/subclass indices, caption
- `superclass_mapping.csv` / `subclass_mapping.csv`
- `train_images/` — flat `0.jpg` … `6287.jpg` (from `train_images.zip`)
- `test_images/` — unlabeled test images (from `test_images.zip`)

`novel` never appears in the training CSV; it is only in the prediction space.

## Generate splits

```sh
python3 data_eval.py split --output splits/main
python3 data_eval.py split --output splits/coarse-bird --hold-out-superclass bird
```

Main experiment: hold out different subclasses for `cal` and `val`. A held-out dog
breed keeps `dog` as its superclass and gets `novel` as its subclass. Coarse
holdout marks that entire superclass as `novel` at both levels.

Each output directory contains `splits.csv`, `labels.json`, and `split_meta.json`.
Image IDs are filenames relative to `train_images/`.

## Score predictions

JSONL with a first line `{"labels": ...}` matching `labels.json`, then one object
per image with `image_path`, `super`, and `sub` probability arrays:

```sh
python3 data_eval.py dummy-preds splits/main splits/main/example_predictions_val.jsonl
python3 data_eval.py score splits/main splits/main/example_predictions_val.jsonl --split val
```

Use `--split cal` for calibration checks. Cross-entropy uses natural log and
floors the target probability at `1e-15`.

## Current shared split (seed 4776)

| split | images | notes |
| --- | ---: | --- |
| fit | 3548 | 63 seen subclasses |
| cal | 1295 | 12 held-out subclasses → novel sub |
| val | 1445 | 12 different held-out subclasses → novel sub |

No held-out subclass appears in `fit` (leakage check passes).
