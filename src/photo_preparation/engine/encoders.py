# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Image encoders of generative models, used as attack surrogates."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from typing import Protocol

import torch

logger = logging.getLogger(__name__)


class LatentEncoder(Protocol):
    """Maps RGB images (N, 3, H, W) in [0, 1], float32, to latents (float32)."""

    device: torch.device

    def encode(self, images: torch.Tensor) -> torch.Tensor: ...

    def set_gradient_checkpointing(self, enabled: bool) -> None: ...


class StableDiffusionVaeEncoder:
    """Encoder of the Stable Diffusion 1.x VAE (``stabilityai/sd-vae-ft-mse``, MIT license).

    Fine-tuning methods (LoRA, DreamBooth, textual inversion) train on the
    latents this encoder produces, which makes it the most effective and
    cheapest point to attack (Xue et al., ICLR 2024).
    """

    REPOSITORY = "stabilityai/sd-vae-ft-mse"
    # Pinned so results are reproducible and the weights cannot change silently.
    REVISION = "31f26fdeee1355a5c34592e401dd41e45d25a493"

    def __init__(self, device: torch.device) -> None:
        from diffusers import AutoencoderKL

        self.device = device
        # fp16 halves memory and is fast on tensor cores; CPUs need fp32.
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        vae = _load_cached_first(
            lambda local_only: AutoencoderKL.from_pretrained(
                self.REPOSITORY,
                revision=self.REVISION,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=False,
                local_files_only=local_only,
            )
        )
        del vae.decoder  # only the encoder is attacked
        self._vae = vae.to(device).eval().requires_grad_(False)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        scaled = (images * 2 - 1).to(self.dtype)
        return self._vae.encode(scaled).latent_dist.mean.float()

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if enabled:
            self._vae.enable_gradient_checkpointing()
        else:
            self._vae.disable_gradient_checkpointing()


def _load_cached_first[T](load: Callable[[bool], T]) -> T:
    """Load model weights from the local cache, downloading them only if missing.

    Once downloaded, protecting photos needs no network access and sends no
    requests to the model hub.
    """
    with warnings.catch_warnings():
        # Emitted by diffusers' own use of a deprecated huggingface_hub argument.
        warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")
        try:
            return load(True)
        except OSError:
            logger.info("downloading model weights (first run only)")
            return load(False)
