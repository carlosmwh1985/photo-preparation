# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Protector that leaves the pixels unchanged.

Useful to check the format and metadata handling, and to only add the
data-mining opt-out to a file.
"""

from __future__ import annotations

import numpy as np


class NoopProtector:
    name = "noop"

    def protect(self, pixels: np.ndarray) -> np.ndarray:
        return pixels
