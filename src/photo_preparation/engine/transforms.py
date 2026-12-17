# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Random, differentiable image transformations (Expectation over Transformation).

Websites, platforms and scrapers recompress, resize and filter images. By
optimising the perturbation through random versions of these operations, it
keeps working after them instead of only on the exact pixels we wrote.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from kornia.enhance import jpeg_codec_differentiable
from kornia.filters import gaussian_blur2d


@dataclass(frozen=True)
class TransformProbabilities:
    identity: float = 0.25
    jpeg: float = 0.35
    resize: float = 0.25
    blur: float = 0.15


@dataclass(frozen=True)
class RandomTransforms:
    probabilities: TransformProbabilities = TransformProbabilities()
    jpeg_quality: tuple[float, float] = (70.0, 95.0)
    resize_scale: tuple[float, float] = (0.5, 0.9)
    blur_sigma: tuple[float, float] = (0.3, 1.0)

    def __call__(self, images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Apply one random transformation to a batch of RGB images (N, 3, H, W) in [0, 1]."""
        p = self.probabilities
        choice = _uniform(generator, 0.0, p.identity + p.jpeg + p.resize + p.blur)
        if choice < p.identity:
            return images
        if choice < p.identity + p.jpeg:
            return jpeg(images, _uniform(generator, *self.jpeg_quality))
        if choice < p.identity + p.jpeg + p.resize:
            return resize_round_trip(images, _uniform(generator, *self.resize_scale))
        return blur(images, _uniform(generator, *self.blur_sigma))


def jpeg(images: torch.Tensor, quality: float) -> torch.Tensor:
    # The codec works on 16x16 macroblocks; pad like an encoder would.
    height, width = images.shape[-2:]
    pad_bottom, pad_right = -height % 16, -width % 16
    padded = F.pad(images, (0, pad_right, 0, pad_bottom), mode="replicate")
    quality_tensor = torch.tensor([quality], device=images.device, dtype=images.dtype)
    coded = jpeg_codec_differentiable(padded, quality_tensor)
    return coded[..., :height, :width]


def resize_round_trip(images: torch.Tensor, scale: float) -> torch.Tensor:
    """Downscale (as a website would) and scale back so the shape is unchanged."""
    size = images.shape[-2:]
    small = F.interpolate(images, scale_factor=scale, mode="bilinear", antialias=True)
    return F.interpolate(small, size=size, mode="bilinear", align_corners=False)


def blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    return gaussian_blur2d(images, (5, 5), (sigma, sigma))


def _uniform(generator: torch.Generator, low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand(1, generator=generator))
