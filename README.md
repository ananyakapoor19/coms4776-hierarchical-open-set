# COMS 4776 project

Hierarchical open-set classification for bird / dog / reptile.

## Layout

```
data/           # CSVs, zips, splits, extracted images
src/            # training, scoring, calibration, and test-inference scripts
results/        # tracked metrics by model (linear_probe, v1, v2, coarse, table1_summary.csv)
runs/           # local checkpoints and predictions (gitignored)
notebooks/      # exploratory and Colab runner notebooks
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
# Proposal-exact V1 (ViT-B-16 + 10x smaller backbone LR):
python src/train_v1.py --model ViT-B-16 --epochs 20 --lr 5e-4 --backbone-lr-mult 0.1 --output-dir runs/v1_vitb16_ft
# Mixup off ablation (optional):
python src/train_v1.py --epochs 20 --output-dir runs/v1_e20_nomix --variants hier --mixup 0 --cutmix 0

# Model V2 (Decoupled Dual-Encoder: CLIP ViT-B/32 super + ConvNeXt-Small sub CosineHead):
python src/train_v2.py --epochs 20 --lr 5e-4 --backbone-lr-mult 0.1 --cosine-lr --output-dir runs/v2_aug
```

## Calibration (Stage 2)

Fits energy-only and energy+PCA residual novel logits (proposal ablation), with hierarchy coupling by default (supports `linear_probe`, `v1`, and `v2` checkpoints):

```sh
python src/calibrate.py \
  --checkpoint runs/v2_aug/no_hier/v2.pt \
  --output-dir runs/v2_aug/no_hier/calibrated \
  --score-mode energy energy_pca
```

## Full 87-Subclass Test Inference & Colab Notebooks

To reproduce all experiments (including coarse hold-out rotations and full 87-subclass inference on `test_images.zip`) on Google Colab GPU, see:
- `notebooks/end_to_end_pipeline_colab.ipynb` (end-to-end training, calibration, coarse rotations, Table 1 summary, and test submission)
- `notebooks/model_v2_colab.ipynb` (Model V2 + evaluation notebook)
- `src/run_test_fix_colab.py` (aligned 87-subclass test inference using saved `v2_full`, `v2_aug`, and `v2_coarse_bird` checkpoints)
