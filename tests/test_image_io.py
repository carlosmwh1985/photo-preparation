# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from conftest import SRGB_ICC, make_jpeg, make_tiff
from PIL import Image

from photo_preparation.errors import UnsupportedImageError
from photo_preparation.image_io import ImageFormat, JpegParams, load_image, save_image
from photo_preparation.pipeline import psnr


@pytest.mark.parametrize(
    ("mode", "subsampling", "progressive"),
    [("RGB", 0, False), ("RGB", 1, False), ("RGB", 2, False), ("RGB", 2, True), ("L", 0, False)],
)
def test_jpeg_round_trip_keeps_encoder_settings(
    tmp_path: Path, mode: str, subsampling: int, progressive: bool
) -> None:
    source = make_jpeg(
        tmp_path / "in.jpg", mode=mode, subsampling=subsampling, progressive=progressive
    )
    original = load_image(source)
    save_image(original, tmp_path / "out.jpg")
    written = load_image(tmp_path / "out.jpg")

    assert written.format is ImageFormat.JPEG
    assert isinstance(original.params, JpegParams)
    assert isinstance(written.params, JpegParams)
    assert written.pixels.shape == original.pixels.shape
    assert written.params.qtables == original.params.qtables
    assert written.params.subsampling == original.params.subsampling
    assert written.params.progressive is progressive
    assert written.params.icc_profile == (SRGB_ICC if mode == "RGB" else None)
    # Decoding and re-encoding with identical tables is close to lossless.
    assert psnr(original.quantized(), written.quantized(), 255) > 40


@pytest.mark.parametrize(
    "options",
    [
        {"dtype": np.uint8, "compression": "lzw"},
        {"dtype": np.uint16, "compression": "zlib", "predictor": True},
        {"dtype": np.uint16, "compression": None},
        {"dtype": np.uint16, "channels": 1},
        {"dtype": np.uint8, "extrasamples": ("unassalpha",)},
        {
            "dtype": np.uint16,
            "planarconfig": "separate",
            "byteorder": ">",
            "tile": (32, 32),
            "compression": "zstd",
        },
    ],
    ids=["8bit-lzw", "16bit-deflate", "16bit-raw", "16bit-gray", "8bit-rgba", "16bit-planar-be"],
)
def test_tiff_round_trip_is_lossless(tmp_path: Path, options: dict) -> None:
    source = make_tiff(tmp_path / "in.tif", **options)
    original = load_image(source)
    save_image(original, tmp_path / "out.tif")
    written = load_image(tmp_path / "out.tif")

    assert written.format is ImageFormat.TIFF
    assert written.dtype == original.dtype
    assert written.params == original.params
    np.testing.assert_array_equal(written.quantized(), original.quantized())
    if original.extra is not None:
        np.testing.assert_array_equal(written.extra, original.extra)
    with tifffile.TiffFile(tmp_path / "out.tif") as tif:
        page = tif.pages[0]
        assert isinstance(page, tifffile.TiffPage)
        tag_names = {tag.name for tag in page.tags}
    assert "Software" not in tag_names
    assert "ImageDescription" not in tag_names


def test_with_pixels_rejects_shape_change(tmp_path: Path) -> None:
    image = load_image(make_jpeg(tmp_path / "in.jpg"))
    with pytest.raises(ValueError, match="shape"):
        image.with_pixels(image.pixels[:10])


def test_with_pixels_clips_to_valid_range(tmp_path: Path) -> None:
    image = load_image(make_jpeg(tmp_path / "in.jpg"))
    clipped = image.with_pixels(image.pixels * 3 - 1)
    assert clipped.pixels.min() >= 0.0 and clipped.pixels.max() <= 1.0


def _png(path: Path) -> Path:
    Image.new("RGB", (8, 8)).save(path, format="PNG")
    return path


def _cmyk_jpeg(path: Path) -> Path:
    Image.new("CMYK", (8, 8)).save(path, format="JPEG")
    return path


def _multipage_tiff(path: Path) -> Path:
    with tifffile.TiffWriter(path) as tif:
        tif.write(np.zeros((8, 8, 3), np.uint8), photometric="rgb")
        tif.write(np.zeros((4, 4, 3), np.uint8), photometric="rgb")
    return path


def _float_tiff(path: Path) -> Path:
    tifffile.imwrite(path, np.zeros((8, 8, 3), np.float32), photometric="rgb")
    return path


def _jpeg_compressed_tiff(path: Path) -> Path:
    tifffile.imwrite(path, np.zeros((16, 16, 3), np.uint8), photometric="rgb", compression="jpeg")
    return path


@pytest.mark.parametrize(
    "factory", [_png, _cmyk_jpeg, _multipage_tiff, _float_tiff, _jpeg_compressed_tiff]
)
def test_unsupported_files_are_rejected(tmp_path: Path, factory) -> None:
    path = factory(tmp_path / "file")
    with pytest.raises(UnsupportedImageError):
        load_image(path)
