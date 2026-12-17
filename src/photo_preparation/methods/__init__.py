# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Registry of protection methods."""

from __future__ import annotations

from collections.abc import Callable

from photo_preparation.methods.base import Protector, Strength
from photo_preparation.methods.noop import NoopProtector

__all__ = ["Protector", "Strength", "available_methods", "get_protector"]


def _noop(strength: Strength) -> Protector:
    return NoopProtector()


def _encoder_attack(strength: Strength) -> Protector:
    # Imported lazily: it pulls in torch and diffusers, which take seconds to load.
    from photo_preparation.methods.encoder_attack import PRESETS, EncoderAttackProtector

    return EncoderAttackProtector(settings=PRESETS[strength])


_REGISTRY: dict[str, Callable[[Strength], Protector]] = {
    "noop": _noop,
    "encoder": _encoder_attack,
}


def available_methods() -> list[str]:
    return sorted(_REGISTRY)


def get_protector(name: str, strength: Strength = Strength.MEDIUM) -> Protector:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown method {name!r}; available: {', '.join(available_methods())}"
        ) from None
    return factory(strength)
