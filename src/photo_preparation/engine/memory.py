# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose a tile size that fits in the GPU memory that is actually free.

Desktop applications (browser, IDE, compositor) share the GPU, so the free
memory, not the card's size, decides what fits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TileConfig:
    size: int
    gradient_checkpointing: bool
    # Peak extra memory of one optimisation step with the SD VAE encoder in
    # fp16, measured on an RTX 2060 and rounded up with ~25% margin for the
    # transformations and allocator fragmentation.
    required_mib: int


# Largest (fastest per call overhead) first. Time per pixel is about the same
# for all sizes; checkpointing costs ~35% more time for ~35% less memory.
TILE_CONFIGS = (
    TileConfig(512, False, 1950),
    TileConfig(512, True, 1300),
    TileConfig(384, False, 1100),
    TileConfig(384, True, 750),
    TileConfig(256, False, 500),
    TileConfig(256, True, 350),
)

CPU_TILE_CONFIG = TileConfig(512, False, 0)


def tile_plan(device: torch.device, tile_size: int | None = None) -> list[TileConfig]:
    """Tile configurations to try in order: the first one that fits, then smaller fallbacks."""
    if device.type != "cuda":
        return [CPU_TILE_CONFIG]
    candidates = [c for c in TILE_CONFIGS if tile_size is None or c.size <= tile_size]
    if not candidates:
        raise ValueError(f"tile size must be at least {TILE_CONFIGS[-1].size}")
    free_mib = free_memory_mib(device)
    for index, config in enumerate(candidates):
        if config.required_mib <= free_mib:
            return candidates[index:]
    # Nothing fits by the estimate; try the smallest anyway.
    return candidates[-1:]


def free_memory_mib(device: torch.device) -> int:
    """Memory available to us: free on the device plus what PyTorch has cached but not used."""
    free = torch.cuda.mem_get_info(device)[0]
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return (free + cached) // 2**20
