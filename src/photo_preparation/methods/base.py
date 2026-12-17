# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Interface every protection method implements."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

import numpy as np


class Strength(StrEnum):
    """Trade-off between visibility of the perturbation and protection."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Protector(Protocol):
    """Adds a protective perturbation to an image.

    ``protect`` receives the colour channels as float32 in [0, 1] with shape
    (height, width, channels), in the image's stored orientation and colour
    space, and must return an array of the same shape.
    """

    name: str

    def protect(self, pixels: np.ndarray) -> np.ndarray: ...
