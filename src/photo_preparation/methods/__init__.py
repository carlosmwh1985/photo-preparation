# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Registry of protection methods."""

from __future__ import annotations

from collections.abc import Callable

from photo_preparation.methods.base import Protector
from photo_preparation.methods.noop import NoopProtector

__all__ = ["Protector", "available_methods", "get_protector"]

_REGISTRY: dict[str, Callable[[], Protector]] = {
    NoopProtector.name: NoopProtector,
}


def available_methods() -> list[str]:
    return sorted(_REGISTRY)


def get_protector(name: str) -> Protector:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown method {name!r}; available: {', '.join(available_methods())}"
        ) from None
    return factory()
