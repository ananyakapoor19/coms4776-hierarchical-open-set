"""Project root and common default paths."""

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
DATA_DIR = ROOT / "data"
SPLITS_MAIN = DATA_DIR / "splits" / "main"
IMAGE_ROOT = DATA_DIR / "train_images"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
DATA_EVAL = SRC_DIR / "data_eval.py"
