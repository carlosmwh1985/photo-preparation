# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Target pattern for targeted encoder attacks.

The perturbation pushes the latent representation of the photo towards the
latent of this pattern. A model fine-tuned on protected photos then learns the
pattern's texture instead of the photo's content and style (the approach of
Mist and of Xue et al., ICLR 2024). The pattern is generated, so it carries no
third-party copyright.
"""

from __future__ import annotations

import math

import torch


def target_pattern(top: int, left: int, height: int, width: int) -> torch.Tensor:
    """Region of an infinite, high-contrast colour pattern, shape (3, height, width).

    The pattern is defined in image coordinates, so neighbouring tiles join up
    seamlessly.
    """
    y = torch.arange(top, top + height, dtype=torch.float32).unsqueeze(1)
    x = torch.arange(left, left + width, dtype=torch.float32).unsqueeze(0)
    tau = 2 * math.pi
    red = torch.sin(tau * x / 7) * torch.sin(tau * y / 11)
    green = torch.sin(tau * (x + y) / 9)
    blue = torch.cos(tau * (x - 2 * y) / 13)
    pattern = torch.stack([red, green, blue]) * 0.5 + 0.5
    return pattern.expand(3, height, width).contiguous()
