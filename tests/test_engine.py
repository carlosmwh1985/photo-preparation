# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import itertools
import logging
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import sample_pixels
from torch import nn

from photo_preparation.engine import memory
from photo_preparation.engine.attack import OptimiserSettings, targeted_encoder_attack
from photo_preparation.engine.encoders import LatentEncoder
from photo_preparation.engine.masks import texture_mask
from photo_preparation.engine.memory import CPU_TILE_CONFIG, TILE_CONFIGS, tile_plan
from photo_preparation.engine.targets import target_pattern
from photo_preparation.engine.tiling import tiles
from photo_preparation.engine.transforms import RandomTransforms, blur, jpeg, resize_round_trip
from photo_preparation.errors import UnsupportedImageError
from photo_preparation.methods import Strength, encoder_attack, get_protector
from photo_preparation.methods.encoder_attack import (
    PRESETS,
    AttackSettings,
    EncoderAttackProtector,
)

CPU = torch.device("cpu")


class FakeEncoder:
    """Small random conv net with the VAE's 8x downsampling, for fast CPU tests."""

    def __init__(self, device: torch.device = CPU) -> None:
        torch.manual_seed(0)
        self.device = device
        self.network = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 4, 3, stride=2, padding=1),
        ).requires_grad_(False)
        self.checkpointing: list[bool] = []

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images * 2 - 1)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.checkpointing.append(enabled)


def photo(height: int = 96, width: int = 128, channels: int = 3) -> np.ndarray:
    return sample_pixels(height, width, channels, np.uint8).astype(np.float32) / 255


# --- tiling -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("height", "width", "size", "overlap"),
    [
        (100, 80, 512, 32),
        (576, 1024, 512, 32),
        (4000, 6000, 384, 32),
        (513, 513, 512, 32),
        (1365, 2048, 256, 32),
    ],
)
def test_tiles_cover_image_with_overlap(height: int, width: int, size: int, overlap: int) -> None:
    plan = tiles(height, width, size, overlap)
    covered = np.zeros((height, width), dtype=np.int32)
    for tile in plan:
        assert tile.height <= size and tile.width <= size
        assert tile.top >= 0 and tile.left >= 0
        assert tile.top + tile.height <= height and tile.left + tile.width <= width
        covered[tile.rows, tile.columns] += 1
    assert covered.min() >= 1

    tops = sorted({tile.top for tile in plan})
    for upper, lower in zip(tops, tops[1:], strict=False):
        # Starts are rounded, so the overlap may be one pixel short.
        assert upper + plan[0].height - lower >= overlap - 1


def test_balanced_tiles_avoid_redundant_work() -> None:
    plan = tiles(576, 1024, 512, 32)
    processed = sum(tile.height * tile.width for tile in plan)
    assert processed < 1.25 * 576 * 1024


def test_tiles_reject_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        tiles(100, 100, 64, 64)


# --- masks, targets, transforms ---------------------------------------------


def test_texture_mask_is_low_in_smooth_and_high_in_textured_areas() -> None:
    image = torch.full((3, 64, 128), 0.5)
    image[:, :, 64:] += torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(0)) * 0.1
    mask = texture_mask(image, floor=0.2)
    assert mask.shape == (1, 64, 128)
    assert mask.min() >= 0.2 - 1e-6 and mask.max() <= 1 + 1e-6
    assert mask[:, :, :50].mean() < 0.25
    assert mask[:, :, 80:].mean() > 0.9


def test_target_pattern_is_continuous_across_tiles() -> None:
    whole = target_pattern(5, 7, 32, 64)
    right = target_pattern(5, 7 + 32, 32, 32)
    assert whole.shape == (3, 32, 64)
    torch.testing.assert_close(whole[:, :, 32:], right)
    assert whole.min() >= 0 and whole.max() <= 1


@pytest.mark.parametrize(
    "transform",
    [lambda x: jpeg(x, 80.0), lambda x: resize_round_trip(x, 0.6), lambda x: blur(x, 0.8)],
    ids=["jpeg", "resize", "blur"],
)
def test_transforms_keep_shape_and_are_differentiable(transform) -> None:
    images = torch.rand(1, 3, 50, 70, requires_grad=True)  # not a multiple of 16
    output = transform(images)
    assert output.shape == images.shape
    output.sum().backward()
    assert images.grad is not None and images.grad.abs().sum() > 0


def test_random_transforms_are_reproducible() -> None:
    images = torch.rand(1, 3, 32, 32)
    first = RandomTransforms()(images, torch.Generator().manual_seed(3))
    second = RandomTransforms()(images, torch.Generator().manual_seed(3))
    torch.testing.assert_close(first, second)


# --- memory planning --------------------------------------------------------


def test_cpu_uses_single_large_tile() -> None:
    assert tile_plan(CPU) == [CPU_TILE_CONFIG]


@pytest.mark.parametrize(
    ("free_mib", "tile_size", "expected_first"),
    [
        (4000, None, TILE_CONFIGS[0]),
        (1200, None, TILE_CONFIGS[2]),
        (100, None, TILE_CONFIGS[-1]),
        (4000, 384, TILE_CONFIGS[2]),
    ],
)
def test_gpu_plan_starts_with_largest_fitting_tile(
    monkeypatch: pytest.MonkeyPatch, free_mib: int, tile_size: int | None, expected_first
) -> None:
    monkeypatch.setattr(memory, "free_memory_mib", lambda device: free_mib)
    plan = tile_plan(torch.device("cuda"), tile_size)
    assert plan[0] == expected_first
    # Fallbacks follow in decreasing memory order.
    assert [c.required_mib for c in plan] == sorted((c.required_mib for c in plan), reverse=True)


def test_tile_size_below_minimum_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "free_memory_mib", lambda device: 4000)
    with pytest.raises(ValueError):
        tile_plan(torch.device("cuda"), 128)


# --- optimisation -----------------------------------------------------------


def test_attack_moves_towards_target_within_limits() -> None:
    encoder = FakeEncoder()
    image = torch.from_numpy(photo(64, 64)).permute(2, 0, 1)
    budget = torch.full((1, 64, 64), 8 / 255)
    target = encoder.encode(target_pattern(0, 0, 64, 64).unsqueeze(0))
    result = targeted_encoder_attack(
        encoder,
        image,
        torch.zeros_like(image),
        budget,
        target,
        OptimiserSettings(steps=30, dissimilarity_budget=0.02),
        RandomTransforms(),
        torch.Generator().manual_seed(0),
    )
    assert result.delta.abs().max() <= 8 / 255 + 1e-6
    assert ((image + result.delta) >= 0).all() and ((image + result.delta) <= 1).all()
    assert result.relative_loss < 0.95
    # The visibility penalty keeps the dissimilarity close to its budget.
    assert result.dissimilarity < 0.03


@pytest.mark.parametrize("channels", [3, 1])
def test_protector_output_respects_budget(channels: int) -> None:
    settings = AttackSettings(epsilon=8 / 255, dissimilarity_budget=0.02, steps=5)
    protector = EncoderAttackProtector(settings=settings, device=CPU, encoder_factory=FakeEncoder)
    pixels = photo(channels=channels)
    protected = protector.protect(pixels)
    assert protected.shape == pixels.shape
    assert protected.dtype == np.float32
    assert np.abs(protected - pixels).max() <= 8 / 255 + 1e-6
    assert np.abs(protected - pixels).max() > 0


def test_protector_rejects_tiny_images() -> None:
    protector = EncoderAttackProtector(device=CPU, encoder_factory=FakeEncoder)
    with pytest.raises(UnsupportedImageError, match="too small"):
        protector.protect(photo(32, 200))


def test_protector_falls_back_to_smaller_tiles_on_out_of_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OutOfMemoryOnLargeTiles(FakeEncoder):
        def encode(self, images: torch.Tensor) -> torch.Tensor:
            if not self.checkpointing[-1]:
                raise torch.OutOfMemoryError("simulated")
            return super().encode(images)

    monkeypatch.setattr(
        encoder_attack, "tile_plan", lambda device, tile_size: [TILE_CONFIGS[0], TILE_CONFIGS[1]]
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    encoder = OutOfMemoryOnLargeTiles()
    settings = AttackSettings(epsilon=8 / 255, dissimilarity_budget=0.02, steps=2)
    protector = EncoderAttackProtector(
        settings=settings, device=CPU, encoder_factory=lambda device: encoder
    )
    protected = protector.protect(photo())
    assert protected.shape == photo().shape
    assert encoder.checkpointing == [False, True]


@pytest.mark.parametrize("strength", list(Strength))
def test_registry_uses_preset_of_requested_strength(strength: Strength) -> None:
    protector = get_protector("encoder", strength)
    assert isinstance(protector, EncoderAttackProtector)
    assert protector.settings == PRESETS[strength]


def test_encoder_is_loaded_on_first_use_and_reused() -> None:
    loaded: list[torch.device] = []

    def factory(device: torch.device) -> FakeEncoder:
        loaded.append(device)
        return FakeEncoder(device)

    settings = AttackSettings(epsilon=8 / 255, dissimilarity_budget=0.02, steps=1)
    protector = EncoderAttackProtector(settings=settings, device=CPU, encoder_factory=factory)
    assert loaded == []
    protector.protect(photo())
    protector.protect(photo())
    assert loaded == [CPU]


def cpu_protector(
    steps: int = 1, encoder_factory: Callable[[torch.device], LatentEncoder] = FakeEncoder
) -> EncoderAttackProtector:
    settings = AttackSettings(epsilon=8 / 255, dissimilarity_budget=0.02, steps=steps)
    return EncoderAttackProtector(settings=settings, device=CPU, encoder_factory=encoder_factory)


def test_protector_accepts_images_of_minimum_size() -> None:
    size = encoder_attack.MIN_SIZE
    assert cpu_protector().protect(photo(size, size)).shape == (size, size, 3)


def test_protector_changes_smooth_areas_less_than_textured_ones() -> None:
    pixels = photo(64, 128)
    pixels[:, :64] = 0.5  # flat grey half
    protector = cpu_protector(steps=10)
    change = np.abs(protector.protect(pixels) - pixels)
    floor = protector.settings.smooth_area_floor
    # A small margin for the mask's box filter reaching into the textured half.
    assert change[:, :56].max() <= floor * 8 / 255 + 1e-6
    assert change[:, 72:].max() > floor * 8 / 255


def test_protected_photo_encodes_closer_to_target() -> None:
    pixels = photo(64, 64)
    protector = cpu_protector(steps=30)
    protected = protector.protect(pixels)

    def distance(image: np.ndarray) -> float:
        latent = protector.encoder.encode(torch.from_numpy(image).permute(2, 0, 1)[None])
        target = protector.encoder.encode(target_pattern(0, 0, 64, 64)[None])
        return float((latent - target).norm())

    assert distance(protected) < 0.95 * distance(pixels)


def test_protector_raises_when_every_tile_size_runs_out_of_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class AlwaysOutOfMemory(FakeEncoder):
        def encode(self, images: torch.Tensor) -> torch.Tensor:
            raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(
        encoder_attack, "tile_plan", lambda device, tile_size: [TILE_CONFIGS[0], TILE_CONFIGS[1]]
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    protector = cpu_protector(encoder_factory=lambda device: AlwaysOutOfMemory())
    with pytest.raises(torch.OutOfMemoryError):
        protector.protect(photo())


def test_verbose_progress_estimates_remaining_time(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = itertools.count(100, 10)  # start at 100 s, each tile takes 10 s
    monkeypatch.setattr(encoder_attack, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(encoder_attack, "tile_plan", lambda device, tile_size: [TILE_CONFIGS[-2]])
    caplog.set_level(logging.DEBUG, logger=encoder_attack.__name__)

    cpu_protector().protect(photo(300, 300))  # 2 x 2 tiles of 256 px

    progress = [r.getMessage() for r in caplog.records if r.getMessage().startswith("tile ")]
    progress = [message for message in progress if "done" in message]
    assert progress == [
        "tile 1/4 done, 10 s elapsed, ~30 s left",
        "tile 2/4 done, 20 s elapsed, ~20 s left",
        "tile 3/4 done, 30 s elapsed, ~10 s left",
        "tile 4/4 done, 40 s elapsed, ~0 s left",
    ]
