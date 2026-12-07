# Hierarchical transfer learning for open-set image classification

COMS 4776 competition pipeline: shared open-set splits and a local evaluator.

## Competition encoding

Official label order (from the released mappings):

- Super: `bird`, `dog`, `reptile`, `novel` (indices 0–3)
- Sub: 87 training subclasses (indices 0–86) plus `novel` (index 87)

Dataset layout under `data/`:

- `train_data.csv` — image id, superclass/subclass indices, caption
- `superclass_mapping.csv` / `subclass_mapping.csv`
- `train_images.zip` / `test_images.zip`
- `train_images/` — flat `0.jpg` … `6287.jpg` (unzip locally)
- `test_images/` — unlabeled test images (unzip locally)
- `splits/` — locked fit / cal / val manifests

`novel` never appears in the training CSV; it is only in the prediction space.

```sh
unzip -o data/train_images.zip -d data
unzip -o data/test_images.zip -d data
```

## Generate splits

```sh
python3 data_eval.py split --output data/splits/main
python3 data_eval.py split --output data/splits/coarse-bird --hold-out-superclass bird
```

Main experiment: hold out different subclasses for `cal` and `val`. A held-out dog
breed keeps `dog` as its superclass and gets `novel` as its subclass. Coarse
holdout marks that entire superclass as `novel` at both levels.

Each output directory contains `splits.csv`, `labels.json`, and `split_meta.json`.
Image IDs are filenames relative to `data/train_images/`.

## Score predictions

JSONL with a first line `{"labels": ...}` matching `labels.json`, then one object
per image with `image_path`, `super`, and `sub` probability arrays:

```sh
python3 data_eval.py dummy-preds data/splits/main data/splits/main/example_predictions_val.jsonl
python3 data_eval.py score data/splits/main data/splits/main/example_predictions_val.jsonl --split val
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
