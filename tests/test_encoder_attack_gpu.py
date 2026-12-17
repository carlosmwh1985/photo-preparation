# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration test with the real Stable Diffusion VAE on the GPU.

Downloads the VAE weights (~335 MB) on first run.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import sample_pixels

from photo_preparation.evaluation.latent import latent_effect
from photo_preparation.methods.base import Strength
from photo_preparation.methods.encoder_attack import PRESETS, EncoderAttackProtector
from photo_preparation.pipeline import psnr

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


def test_encoder_attack_changes_latents_and_survives_jpeg() -> None:
    pixels = sample_pixels(256, 320, 3, np.uint8).astype(np.float32) / 255
    protector = EncoderAttackProtector(settings=PRESETS[Strength.MEDIUM])

    protected = protector.protect(pixels)

    assert np.abs(protected - pixels).max() <= PRESETS[Strength.MEDIUM].epsilon + 1e-6
    assert psnr(np.rint(pixels * 255), np.rint(protected * 255), 255) > 33
    effects = {
        effect.condition: effect for effect in latent_effect(protector.encoder, pixels, protected)
    }
    assert effects["none"].relative_shift > 0.15
    assert effects["jpeg-75"].relative_shift > 0.1
    assert effects["none"].target_progress > 0
