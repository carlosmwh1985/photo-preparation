# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Split large photos into overlapping tiles that fit in GPU memory."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    top: int
    left: int
    height: int
    width: int

    @property
    def rows(self) -> slice:
        return slice(self.top, self.top + self.height)

    @property
    def columns(self) -> slice:
        return slice(self.left, self.left + self.width)


def tiles(height: int, width: int, size: int, overlap: int) -> list[Tile]:
    """Equal tiles of at most ``size`` x ``size`` covering the image.

    Uses the fewest tiles per axis that keep at least ``overlap`` pixels between
    neighbours, and makes them only as large as needed: a 576 px axis with
    512 px tiles gets two 304 px tiles instead of two 512 px ones, which would
    process most pixels twice.
    """
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be in [0, {size}), got {overlap}")
    tile_height, tops = _axis(height, size, overlap)
    tile_width, lefts = _axis(width, size, overlap)
    return [Tile(top, left, tile_height, tile_width) for top in tops for left in lefts]


def _axis(length: int, size: int, overlap: int) -> tuple[int, list[int]]:
    """Tile length and start positions along one axis."""
    if length <= size:
        return length, [0]
    count = math.ceil((length - overlap) / (size - overlap))
    needed = math.ceil((length + (count - 1) * overlap) / count)
    # Multiples of 8 match the encoder's downsampling, without exceeding size.
    tile_length = min(size, -(-needed // 8) * 8)
    step = (length - tile_length) / (count - 1)
    return tile_length, [round(index * step) for index in range(count)]
