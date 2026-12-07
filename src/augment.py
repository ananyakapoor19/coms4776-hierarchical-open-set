"""Train-time augmentation, Mixup/CutMix, and label-smoothed CE helpers."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image


def build_train_preprocess(
    eval_preprocess,
    *,
    hflip: bool = True,
    randaugment_magnitude: int = 9,
    randaugment_ops: int = 2,
):
    """Keep CLIP resize + normalize; add flip / RandAugment before tensorize."""
    resize = None
    normalize = None
    for transform in eval_preprocess.transforms:
        name = transform.__class__.__name__
        if name == "Resize":
            resize = transform
        elif name == "Normalize":
            normalize = transform
    if resize is None or normalize is None:
        raise ValueError("Expected Resize and Normalize in eval preprocess")

    size = resize.size if isinstance(resize.size, int) else resize.size[0]
    ops: list = [
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
    ]
    if hflip:
        ops.append(T.RandomHorizontalFlip(p=0.5))
    if randaugment_magnitude > 0:
        ops.append(
            T.RandAugment(
                num_ops=randaugment_ops,
                magnitude=randaugment_magnitude,
                interpolation=T.InterpolationMode.BICUBIC,
            )
        )
    ops.extend(
        [
            T.CenterCrop(size),
            T.Lambda(lambda img: img.convert("RGB") if isinstance(img, Image.Image) else img),
            T.ToTensor(),
            T.Normalize(mean=list(normalize.mean), std=list(normalize.std)),
        ]
    )
    return T.Compose(ops)


@dataclass
class MixResult:
    images: torch.Tensor
    super_a: torch.Tensor
    super_b: torch.Tensor
    sub_a: torch.Tensor
    sub_b: torch.Tensor
    lam: float


def _sample_lam(alpha: float) -> float:
    if alpha <= 0:
        return 1.0
    return float(torch.distributions.Beta(alpha, alpha).sample())


def apply_mixup_cutmix(
    images: torch.Tensor,
    super_y: torch.Tensor,
    sub_y: torch.Tensor,
    *,
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
) -> MixResult:
    """Same lambda for super and sub targets so hierarchy stays consistent."""
    if mix_prob <= 0 or (mixup_alpha <= 0 and cutmix_alpha <= 0):
        return MixResult(images, super_y, super_y, sub_y, sub_y, 1.0)
    if random.random() > mix_prob:
        return MixResult(images, super_y, super_y, sub_y, sub_y, 1.0)

    batch = images.size(0)
    index = torch.randperm(batch, device=images.device)
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < 0.5)
    if use_cutmix:
        lam = _sample_lam(cutmix_alpha)
        _, _, height, width = images.shape
        cut_rat = math.sqrt(max(1.0 - lam, 0.0))
        cut_w = max(1, int(width * cut_rat))
        cut_h = max(1, int(height * cut_rat))
        cx = random.randint(0, width - 1)
        cy = random.randint(0, height - 1)
        x1 = max(cx - cut_w // 2, 0)
        y1 = max(cy - cut_h // 2, 0)
        x2 = min(cx + cut_w // 2, width)
        y2 = min(cy + cut_h // 2, height)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (width * height))
    else:
        lam = _sample_lam(mixup_alpha)
        mixed = lam * images + (1.0 - lam) * images[index]

    return MixResult(
        mixed,
        super_y,
        super_y[index],
        sub_y,
        sub_y[index],
        lam,
    )


def mixed_ce(
    criterion: nn.Module,
    logits: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    if lam >= 1.0 - 1e-8:
        return criterion(logits, targets_a)
    return lam * criterion(logits, targets_a) + (1.0 - lam) * criterion(logits, targets_b)
