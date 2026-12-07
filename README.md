# COMS 4776 project

Hierarchical open-set classification for bird / dog / reptile.

## Layout

```
data/           # CSVs, zips, splits, extracted images
src/            # training, scoring, calibration scripts
results/        # tracked metrics by model
  linear_probe/
  v1/
runs/           # local checkpoints and predictions (gitignored)
notebooks/      # exploratory notebooks
docs/           # local PDFs (gitignored)
```

## Data

Everything lives under `data/`:

- `train_data.csv`
- `superclass_mapping.csv`, `subclass_mapping.csv`
- `train_images.zip`, `test_images.zip`
- `splits/` (fit / cal / val)

Unzip images:

```sh
unzip -o data/train_images.zip -d data
unzip -o data/test_images.zip -d data
```

Label order from the official mappings:

- super: bird, dog, reptile, novel (0-3)
- sub: training subclasses 0-86, then novel (87)

## Splits

```sh
python src/data_eval.py split --output data/splits/main
python src/data_eval.py split --output data/splits/coarse-bird --hold-out-superclass bird
```

Main split holds out different subclasses for cal and val. Held-out breeds keep their superclass and get `novel` as the subclass label. Coarse holdout marks a whole superclass as novel.

Current main split (seed 4776):

| split | images |
| --- | ---: |
| fit | 3548 |
| cal | 1295 |
| val | 1445 |

## Scoring

Predictions are JSONL. First line is `{"labels": ...}` matching `labels.json`. Then one line per image with `image_path`, `super`, and `sub` probability lists.

```sh
python src/data_eval.py score data/splits/main path/to/preds.jsonl --split val
```

## Training (Models 1–2)

Stage 1 uses RandAugment, horizontal flips, Mixup/CutMix (same λ for super and sub), label-smoothed CE, and AdamW weight decay. Mixup/CutMix are disabled for the last `--mixup-off-epochs` epochs.

```sh
python src/train_linear_probe.py --epochs 20 --output-dir runs/linear_probe_e20 --tau 0.05
python src/tune_tau.py --checkpoint runs/linear_probe_e20/linear_probe.pt --output-dir runs/linear_probe_e20

python src/train_v1.py --epochs 20 --output-dir runs/v1_e20 --tau 0.05
# Mixup off ablation (optional):
python src/train_v1.py --epochs 20 --output-dir runs/v1_e20_nomix --variants hier --mixup 0 --cutmix 0
```

## Calibration (Stage 2)

Fits energy-only and energy+PCA residual novel logits (proposal ablation), with hierarchy coupling by default:

```sh
python src/calibrate.py \
  --checkpoint runs/v1_e20/hier/v1.pt \
  --output-dir runs/v1_e20/hier/calibrated \
  --score-mode energy energy_pca
```
