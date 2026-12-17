# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where the perturbation may be strong and where it must stay faint.

Noise is easy to see in smooth areas (sky, skin, studio backgrounds) and hard
to see in textured ones (hair, foliage, fabric). The mask scales the
perturbation budget by local contrast, a simple form of visual masking.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def texture_mask(
    pixels: torch.Tensor, *, floor: float = 0.35, reference: float = 0.04, window: int = 7
) -> torch.Tensor:
    """Per-pixel budget factor in [floor, 1] for an image of shape (C, H, W) in [0, 1].

    ``reference`` is the local standard deviation of luminance at which the
    full budget is allowed.
    """
    luminance = pixels.mean(dim=0, keepdim=True).unsqueeze(0)
    mean = _box_filter(luminance, window)
    variance = (_box_filter(luminance**2, window) - mean**2).clamp_min(0)
    mask = (variance.sqrt() / reference).clamp(floor, 1.0)
    # Smooth the mask so the budget changes gradually, without visible edges.
    return _box_filter(mask, window).squeeze(0)


def _box_filter(image: torch.Tensor, window: int) -> torch.Tensor:
    padding = window // 2
    padded = F.pad(image, (padding, padding, padding, padding), mode="replicate")
    return F.avg_pool2d(padded, window, stride=1)
