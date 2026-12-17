# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Format-faithful image reading and writing."""

from __future__ import annotations

from pathlib import Path

from photo_preparation.errors import UnsupportedImageError
from photo_preparation.image_io.jpeg import read_jpeg, write_jpeg
from photo_preparation.image_io.model import ImageData, ImageFormat, JpegParams, TiffParams
from photo_preparation.image_io.tiff import read_tiff, write_tiff

__all__ = [
    "ImageData",
    "ImageFormat",
    "JpegParams",
    "TiffParams",
    "detect_format",
    "load_image",
    "save_image",
]

_JPEG_MAGIC = b"\xff\xd8\xff"
_TIFF_MAGICS = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def detect_format(path: Path) -> ImageFormat:
    """Detect the format from the file content, not the extension."""
    with open(path, "rb") as file:
        header = file.read(4)
    if header.startswith(_JPEG_MAGIC):
        return ImageFormat.JPEG
    if header in _TIFF_MAGICS:
        return ImageFormat.TIFF
    raise UnsupportedImageError(f"{path}: unsupported file type (JPEG and TIFF only)")


def load_image(path: Path) -> ImageData:
    match detect_format(path):
        case ImageFormat.JPEG:
            return read_jpeg(path)
        case ImageFormat.TIFF:
            return read_tiff(path)


def save_image(image: ImageData, path: Path) -> None:
    match image.format:
        case ImageFormat.JPEG:
            write_jpeg(image, path)
        case ImageFormat.TIFF:
            write_tiff(image, path)
