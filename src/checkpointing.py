"""Save / resume helpers so training survives laptop sleep or crashes."""

from __future__ import annotations

from pathlib import Path

import torch


LAST_NAME = "checkpoint_last.pt"


def last_path(output_dir: Path) -> Path:
    return output_dir / LAST_NAME


def save_training_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_training_checkpoint(path: Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
