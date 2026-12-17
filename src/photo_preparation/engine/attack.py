# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optimise the perturbation of one tile under a perceptual limit.

Plain sign-gradient PGD pushes nearly every pixel to the edge of its budget,
which shows as a visible mesh in smooth areas of photos. Instead, the
perturbation is optimised with Adam, bounded per pixel by ``budget * tanh(w)``,
and its visibility is limited by a penalty on structural dissimilarity (1 - SSIM),
similar to Glaze's perceptual budget. The optimiser then puts the change where
it is least visible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from kornia.metrics import ssim

from photo_preparation.engine.encoders import LatentEncoder
from photo_preparation.engine.transforms import RandomTransforms

# Scales the loss before backpropagation so small fp16 gradients in the encoder
# do not underflow; Adam is invariant to the scale.
_LOSS_SCALE = 1024.0
_SSIM_WINDOW = 11


@dataclass(frozen=True)
class OptimiserSettings:
    steps: int
    # Allowed structural dissimilarity (1 - SSIM) between original and protected tile.
    dissimilarity_budget: float
    learning_rate: float = 0.1
    penalty_weight: float = 20.0


@dataclass(frozen=True)
class TileResult:
    delta: torch.Tensor
    # Target loss relative to the unprotected tile (1 = no progress).
    relative_loss: float
    dissimilarity: float


def targeted_encoder_attack(
    encoder: LatentEncoder,
    image: torch.Tensor,
    delta: torch.Tensor,
    budget: torch.Tensor,
    target_latent: torch.Tensor,
    settings: OptimiserSettings,
    transforms: RandomTransforms,
    generator: torch.Generator,
) -> TileResult:
    """Optimise ``delta`` so ``encoder(image + delta)`` approaches ``target_latent``.

    ``image`` and ``delta`` have shape (C, H, W) with C = 1 or 3; ``budget`` is
    the per-pixel limit of |delta|, shape (1, H, W), and must be positive.
    ``delta`` is the starting point, e.g. from an overlapping neighbour tile.
    """
    with torch.no_grad():
        baseline = F.mse_loss(encoder.encode(_as_rgb_batch(image)), target_latent)
    # Inverse of delta = budget * tanh(w); the clamp keeps atanh finite.
    weights = torch.atanh((delta / budget).clamp(-0.999, 0.999)).requires_grad_(True)
    optimiser = torch.optim.Adam([weights], lr=settings.learning_rate)

    relative_loss = dissimilarity = math.nan
    for _ in range(settings.steps):
        perturbed = (image + budget * torch.tanh(weights)).clamp(0, 1)
        latent = encoder.encode(transforms(_as_rgb_batch(perturbed), generator))
        target_loss = F.mse_loss(latent, target_latent) / baseline
        visibility = _dissimilarity(perturbed, image)
        penalty = F.relu(visibility - settings.dissimilarity_budget)
        loss = target_loss + settings.penalty_weight * penalty

        optimiser.zero_grad(set_to_none=True)
        (loss * _LOSS_SCALE).backward()
        optimiser.step()
        relative_loss, dissimilarity = target_loss.item(), visibility.item()

    with torch.no_grad():
        final = (image + budget * torch.tanh(weights)).clamp(0, 1)
    return TileResult(final - image, relative_loss, dissimilarity)


def _as_rgb_batch(image: torch.Tensor) -> torch.Tensor:
    return image.unsqueeze(0).expand(1, 3, -1, -1)


def _dissimilarity(perturbed: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    return 1 - ssim(perturbed.unsqueeze(0), image.unsqueeze(0), _SSIM_WINDOW).mean()
