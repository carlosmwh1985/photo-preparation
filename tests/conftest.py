# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic test images with realistic encoder settings and metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from photo_preparation.errors import ExifToolNotFoundError
from photo_preparation.metadata import ExifTool

SRGB_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

# Tags a photographer typically has in an exported photo.
RICH_METADATA = [
    "-EXIF:Make=TestCam",
    "-EXIF:Model=Model X",
    "-EXIF:Artist=Jane Photographer",
    "-EXIF:Copyright=(c) 2026 Jane Photographer",
    "-EXIF:DateTimeOriginal=2026:05:01 10:11:12",
    "-EXIF:FNumber=2.8",
    "-EXIF:ISO=200",
    "-EXIF:GPSLatitude=52.52",
    "-EXIF:GPSLatitudeRef=N",
    "-EXIF:Orientation#=6",
    "-IPTC:By-line=Jane Photographer",
    "-IPTC:Keywords=portrait",
    "-IPTC:Keywords=studio",
    "-XMP-dc:Creator=Jane Photographer",
    "-XMP-dc:Rights=All rights reserved",
    "-XMP-dc:Title=Test portrait",
    "-XMP-photoshop:Credit=Jane Photographer",
]


type IntegerDType = type[np.uint8] | type[np.uint16]


def sample_pixels(height: int, width: int, channels: int, dtype: IntegerDType) -> np.ndarray:
    """Smooth gradients, an edge and fine noise, roughly like a photo."""
    rng = np.random.default_rng(42)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    base = [x / width, y / height, (x + y) / (width + height)]
    planes = [(base[i % 3] * 0.8 + 0.1) for i in range(channels)]
    image = np.stack(planes, axis=-1)
    image[height // 3 : height // 2, width // 4 : width // 2] = 0.9
    image += rng.normal(0, 0.02, image.shape)
    max_value = np.iinfo(dtype).max
    return np.clip(np.rint(image * max_value), 0, max_value).astype(dtype)


@pytest.fixture(scope="session")
def exiftool() -> ExifTool:
    try:
        return ExifTool()
    except ExifToolNotFoundError:
        pytest.skip("exiftool is not installed")


def make_jpeg(
    path: Path,
    *,
    mode: str = "RGB",
    size: tuple[int, int] = (96, 64),
    subsampling: int = 2,
    quality: int = 90,
    progressive: bool = False,
    icc: bool = True,
) -> Path:
    width, height = size
    channels = 1 if mode == "L" else 3
    array = sample_pixels(height, width, channels, np.uint8)
    image = Image.fromarray(array[:, :, 0] if channels == 1 else array, mode)
    options: dict[str, object] = {"quality": quality, "progressive": progressive}
    if mode == "RGB":
        options["subsampling"] = subsampling
    if icc and mode == "RGB":
        options["icc_profile"] = SRGB_ICC
    image.save(path, format="JPEG", **options)
    return path


def make_tiff(
    path: Path,
    *,
    dtype: IntegerDType = np.uint16,
    channels: int = 3,
    extrasamples: tuple[str, ...] = (),
    compression: str | None = "zlib",
    predictor: bool = True,
    planarconfig: str = "contig",
    byteorder: Literal["<", ">"] = "<",
    tile: tuple[int, int] | None = None,
    size: tuple[int, int] = (96, 64),
) -> Path:
    width, height = size
    array = sample_pixels(height, width, channels + len(extrasamples), dtype)
    photometric = "rgb" if channels == 3 else "minisblack"
    if array.shape[2] == 1:
        array = array[:, :, 0]
    elif planarconfig == "separate":
        array = np.moveaxis(array, -1, 0)
    tifffile.imwrite(
        path,
        array,
        photometric=photometric,
        planarconfig=planarconfig if array.ndim == 3 else None,
        extrasamples=list(extrasamples) or None,
        compression=compression,
        predictor=predictor if compression else None,
        byteorder=byteorder,
        tile=tile,
        iccprofile=SRGB_ICC if channels == 3 else None,
        resolution=((300, 1), (300, 1)),
        resolutionunit="inch",
        metadata=None,
        software="Test Exporter 1.0",
    )
    return path


def add_metadata(exiftool: ExifTool, path: Path, *, thumbnail_source: Path | None) -> None:
    args: list[str | Path] = ["-q", "-overwrite_original", *RICH_METADATA]
    if thumbnail_source is not None:
        args += [f"-ThumbnailImage<={thumbnail_source}", f"-PhotoshopThumbnail<={thumbnail_source}"]
    exiftool.run(*args, path.resolve())


@pytest.fixture
def red_thumbnail(tmp_path: Path) -> Path:
    """A thumbnail that clearly differs from the photo, to detect stale previews."""
    path = tmp_path / "red_thumbnail.jpg"
    Image.new("RGB", (32, 24), (255, 0, 0)).save(path, format="JPEG")
    return path
