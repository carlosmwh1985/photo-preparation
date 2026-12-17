# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""In-memory representation of a decoded image and how to re-encode it."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal

import numpy as np


class ImageFormat(StrEnum):
    JPEG = "JPEG"
    TIFF = "TIFF"


@dataclass(frozen=True)
class JpegParams:
    """Encoder settings read from the source JPEG, reused when writing."""

    qtables: dict[int, list[int]]
    # Pillow subsampling code (0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0); None for grayscale.
    subsampling: int | None
    progressive: bool
    dpi: tuple[float, float] | None
    icc_profile: bytes | None


@dataclass(frozen=True)
class TiffParams:
    """Encoder settings read from the source TIFF, reused when writing."""

    byteorder: Literal["<", ">"]
    bigtiff: bool
    photometric: int
    planarconfig: int
    compression: int
    predictor: int
    rowsperstrip: int | None
    tile: tuple[int, int] | None
    extrasamples: tuple[int, ...]
    resolution: tuple[tuple[int, int], tuple[int, int]] | None
    resolutionunit: int | None
    icc_profile: bytes | None


@dataclass(frozen=True)
class ImageData:
    """A decoded image in its stored orientation (EXIF Orientation is not applied).

    ``pixels`` holds only the colour channels as float32 in [0, 1] with shape
    (height, width, channels); this is what protection methods work on.
    ``extra`` holds any extra channels (e.g. alpha) in their original dtype,
    passed through untouched.
    """

    format: ImageFormat
    pixels: np.ndarray
    dtype: np.dtype
    params: JpegParams | TiffParams
    extra: np.ndarray | None = None

    @property
    def height(self) -> int:
        return self.pixels.shape[0]

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def max_value(self) -> int:
        return int(np.iinfo(self.dtype).max)

    def with_pixels(self, pixels: np.ndarray) -> ImageData:
        if pixels.shape != self.pixels.shape:
            raise ValueError(f"pixel shape changed from {self.pixels.shape} to {pixels.shape}")
        return replace(self, pixels=np.clip(pixels, 0.0, 1.0).astype(np.float32, copy=False))

    def quantized(self) -> np.ndarray:
        """Colour channels converted back to the stored integer dtype."""
        return to_integer(self.pixels, self.dtype)


def to_float(array: np.ndarray) -> np.ndarray:
    return array.astype(np.float32) / np.float32(np.iinfo(array.dtype).max)


def to_integer(pixels: np.ndarray, dtype: np.dtype) -> np.ndarray:
    max_value = np.iinfo(dtype).max
    return np.clip(np.rint(pixels * max_value), 0, max_value).astype(dtype)
