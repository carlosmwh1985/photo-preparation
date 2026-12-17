# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Targeted attack on the Stable Diffusion VAE encoder.

The photo is changed within a small, texture-adaptive budget so that the VAE
encodes it close to a target pattern. Fine-tuning (LoRA, DreamBooth, textual
inversion) works on these latents, so a model trained on protected photos
learns the pattern rather than the photo. Based on PhotoGuard (Salman et al.,
2023), Mist (Liang et al., 2023) and Xue et al. (ICLR 2024); implemented from
the papers.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import torch

from photo_preparation.engine.attack import OptimiserSettings, targeted_encoder_attack
from photo_preparation.engine.encoders import LatentEncoder, StableDiffusionVaeEncoder
from photo_preparation.engine.masks import texture_mask
from photo_preparation.engine.memory import TileConfig, tile_plan
from photo_preparation.engine.targets import target_pattern
from photo_preparation.engine.tiling import Tile, tiles
from photo_preparation.engine.transforms import RandomTransforms
from photo_preparation.errors import UnsupportedImageError
from photo_preparation.methods.base import Strength

logger = logging.getLogger(__name__)


# Smaller images cannot be encoded meaningfully (the latent is 1/8 of the size).
MIN_SIZE = 64


@dataclass(frozen=True)
class AttackSettings:
    # Hard limit of the change per pixel in textured areas, on the [0, 1] scale.
    epsilon: float
    # Allowed structural dissimilarity (1 - SSIM) per tile: limits visibility.
    dissimilarity_budget: float
    steps: int = 60
    # Fraction of epsilon allowed in perfectly smooth areas.
    smooth_area_floor: float = 0.15
    overlap: int = 32


# Tuned on photos: at these settings the perturbation shows no regular pattern
# at 100% zoom; "high" may show faint mottling in smooth areas.
PRESETS = {
    Strength.LOW: AttackSettings(epsilon=8 / 255, dissimilarity_budget=0.01),
    Strength.MEDIUM: AttackSettings(epsilon=12 / 255, dissimilarity_budget=0.02),
    Strength.HIGH: AttackSettings(epsilon=16 / 255, dissimilarity_budget=0.035),
}


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    logger.warning("no CUDA GPU found; running on CPU will be very slow")
    return torch.device("cpu")


@dataclass
class EncoderAttackProtector:
    name = "encoder"

    settings: AttackSettings = PRESETS[Strength.MEDIUM]
    device: torch.device = field(default_factory=default_device)
    # Largest tile to try; None picks it from the free GPU memory.
    tile_size: int | None = None
    seed: int = 0
    encoder_factory: Callable[[torch.device], LatentEncoder] = StableDiffusionVaeEncoder
    transforms: RandomTransforms = field(default_factory=RandomTransforms)

    @cached_property
    def encoder(self) -> LatentEncoder:
        # Loaded on first use and kept for the following images.
        logger.info("loading surrogate encoder on %s", self.device)
        return self.encoder_factory(self.device)

    def protect(self, pixels: np.ndarray) -> np.ndarray:
        if min(pixels.shape[:2]) < MIN_SIZE:
            raise UnsupportedImageError(
                f"image is too small to protect (minimum {MIN_SIZE} px per side)"
            )
        image = torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1).float()
        budget = self.settings.epsilon * texture_mask(image, floor=self.settings.smooth_area_floor)
        encoder = self.encoder

        plan = tile_plan(self.device, self.tile_size)
        for attempt, config in enumerate(plan):
            try:
                delta = self._protect_tiles(encoder, image, budget, config)
                break
            except torch.OutOfMemoryError:
                if attempt == len(plan) - 1:
                    raise
                logger.warning(
                    "out of GPU memory with %d px tiles, retrying with smaller tiles",
                    config.size,
                )
                torch.cuda.empty_cache()
        return (image + delta).clamp(0, 1).permute(1, 2, 0).numpy()

    def _protect_tiles(
        self,
        encoder: LatentEncoder,
        image: torch.Tensor,
        budget: torch.Tensor,
        config: TileConfig,
    ) -> torch.Tensor:
        encoder.set_gradient_checkpointing(config.gradient_checkpointing)
        generator = torch.Generator().manual_seed(self.seed)
        height, width = image.shape[1:]
        plan = tiles(height, width, config.size, self.settings.overlap)
        logger.info(
            "%dx%d image: %d tile(s) of %dx%d px, %d steps",
            width,
            height,
            len(plan),
            plan[0].width,
            plan[0].height,
            self.settings.steps,
        )
        # Tiles are processed in order on one shared perturbation, so overlaps
        # continue from the neighbouring tile's result instead of being blended.
        delta = torch.zeros_like(image)
        started = time.perf_counter()
        for index, tile in enumerate(plan, start=1):
            delta[:, tile.rows, tile.columns] = self._protect_tile(
                encoder, image, delta, budget, tile, generator
            )
            elapsed = time.perf_counter() - started
            logger.debug(
                "tile %d/%d done, %.0f s elapsed, ~%.0f s left",
                index,
                len(plan),
                elapsed,
                elapsed / index * (len(plan) - index),
            )
        return delta

    def _protect_tile(
        self,
        encoder: LatentEncoder,
        image: torch.Tensor,
        delta: torch.Tensor,
        budget: torch.Tensor,
        tile: Tile,
        generator: torch.Generator,
    ) -> torch.Tensor:
        device = self.device
        region = (slice(None), tile.rows, tile.columns)
        with torch.no_grad():
            target = target_pattern(tile.top, tile.left, tile.height, tile.width)
            target_latent = encoder.encode(target.unsqueeze(0).to(device))
        result = targeted_encoder_attack(
            encoder,
            image[region].to(device),
            delta[region].to(device),
            budget[region].to(device),
            target_latent,
            OptimiserSettings(
                steps=self.settings.steps,
                dissimilarity_budget=self.settings.dissimilarity_budget,
            ),
            self.transforms,
            generator,
        )
        logger.debug(
            "tile at (%d, %d): relative target loss %.3f, dissimilarity %.4f",
            tile.top,
            tile.left,
            result.relative_loss,
            result.dissimilarity,
        )
        return result.delta.cpu()
