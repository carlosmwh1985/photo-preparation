# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Effect of a protection in the encoder's latent space, after real-world processing.

The transformations here are the real, non-differentiable operations (Pillow
JPEG encoding and resizing), not the differentiable approximations used during
optimisation, so the numbers show what survives on an actual website.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from photo_preparation.engine.encoders import LatentEncoder
from photo_preparation.engine.targets import target_pattern

type Condition = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class LatentEffect:
    condition: str
    # How far the protected latent moved from the original one, relative to the
    # original's norm (0 = no effect).
    relative_shift: float
    # Fraction of the distance to the target pattern's latent that was closed
    # (0 = no progress, 1 = latent equals the target).
    target_progress: float


def jpeg_round_trip(quality: int) -> Condition:
    def apply(pixels: np.ndarray) -> np.ndarray:
        buffer = io.BytesIO()
        _to_pil(pixels).save(buffer, format="JPEG", quality=quality)
        return _from_pil(Image.open(buffer))

    return apply


def resize_round_trip(scale: float) -> Condition:
    def apply(pixels: np.ndarray) -> np.ndarray:
        image = _to_pil(pixels)
        small = image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
        )
        return _from_pil(small.resize(image.size, Image.Resampling.BICUBIC))

    return apply


DEFAULT_CONDITIONS: dict[str, Condition] = {
    "none": lambda pixels: pixels,
    "jpeg-85": jpeg_round_trip(85),
    "jpeg-75": jpeg_round_trip(75),
    "resize-50%": resize_round_trip(0.5),
}


def latent_effect(
    encoder: LatentEncoder,
    original: np.ndarray,
    protected: np.ndarray,
    *,
    crop: int = 512,
    conditions: dict[str, Condition] | None = None,
) -> list[LatentEffect]:
    """Compare original and protected photos (H, W, C in [0, 1]) on a centre crop."""
    height, width = original.shape[:2]
    top, left = max((height - crop) // 2, 0), max((width - crop) // 2, 0)
    region = (slice(top, top + crop), slice(left, left + crop))
    original, protected = original[region], protected[region]
    target = target_pattern(top, left, original.shape[0], original.shape[1])

    results = []
    with torch.no_grad():
        target_latent = encoder.encode(target.unsqueeze(0).to(encoder.device))
        for name, condition in (conditions or DEFAULT_CONDITIONS).items():
            original_latent = encoder.encode(_to_tensor(condition(original), encoder.device))
            protected_latent = encoder.encode(_to_tensor(condition(protected), encoder.device))
            shift = (protected_latent - original_latent).norm() / original_latent.norm()
            before = (original_latent - target_latent).norm()
            after = (protected_latent - target_latent).norm()
            results.append(LatentEffect(name, float(shift), float(1 - after / before)))
    return results


def _to_tensor(pixels: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1).float()
    return tensor.expand(3, -1, -1).unsqueeze(0).to(device)


def _to_pil(pixels: np.ndarray) -> Image.Image:
    array = np.clip(np.rint(pixels * 255), 0, 255).astype(np.uint8)
    return Image.fromarray(array[:, :, 0] if array.shape[2] == 1 else array)


def _from_pil(image: Image.Image) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32) / 255
    return array[:, :, np.newaxis] if array.ndim == 2 else array
