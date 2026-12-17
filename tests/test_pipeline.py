# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from conftest import add_metadata, make_jpeg, make_tiff
from PIL import Image

from photo_preparation.errors import PhotoPreparationError
from photo_preparation.image_io import load_image
from photo_preparation.metadata import (
    DEFAULT_DATA_MINING_POLICY,
    EXIF_THUMBNAIL_TAG,
    DataMiningPolicy,
    ExifTool,
)
from photo_preparation.methods import get_protector
from photo_preparation.pipeline import protect_file

pytestmark = pytest.mark.exiftool

# Tags that are expected to differ between the source and the protected file.
_IGNORED_GROUPS = {"SourceFile", "ExifTool", "System", "File", "Composite"}
_EXPECTED_CHANGES = {
    # TIFF layout: where the pixel data sits in the file, not metadata.
    "IFD0:StripOffsets",
    "IFD0:StripByteCounts",
    "IFD0:TileOffsets",
    "IFD0:TileByteCounts",
    "IFD1",  # the thumbnail IFD is rewritten with the new thumbnail
    "Photoshop:PhotoshopThumbnail",
    "XMP-plus:DataMining",
    "XMP-x:XMPToolkit",
}


def metadata_differences(exiftool: ExifTool, source: Path, target: Path) -> dict:
    def relevant(tags: dict) -> dict:
        return {
            key: value
            for key, value in tags.items()
            if key.split(":")[0] not in _IGNORED_GROUPS
            and key not in _EXPECTED_CHANGES
            and key.split(":")[0] not in _EXPECTED_CHANGES
        }

    before = relevant(exiftool.read_tags(source))
    after = relevant(exiftool.read_tags(target))
    return {
        key: (before.get(key), after.get(key))
        for key in before.keys() | after.keys()
        if before.get(key) != after.get(key)
    }


class ShiftProtector:
    """Test protector with a known, visible effect."""

    name = "shift"

    def protect(self, pixels: np.ndarray) -> np.ndarray:
        return pixels + 0.1


class BrokenProtector:
    name = "broken"

    def protect(self, pixels: np.ndarray) -> np.ndarray:
        return pixels[1:]


@pytest.fixture
def jpeg_with_metadata(tmp_path: Path, exiftool: ExifTool, red_thumbnail: Path) -> Path:
    (tmp_path / "in").mkdir()
    path = make_jpeg(tmp_path / "in" / "photo.jpg", size=(320, 200))
    add_metadata(exiftool, path, thumbnail_source=red_thumbnail)
    return path


def test_jpeg_metadata_is_preserved(
    tmp_path: Path, exiftool: ExifTool, jpeg_with_metadata: Path
) -> None:
    target = tmp_path / "out" / "photo.jpg"
    report = protect_file(jpeg_with_metadata, target, get_protector("noop"), exiftool=exiftool)

    assert metadata_differences(exiftool, jpeg_with_metadata, target) == {}
    tags = exiftool.read_tags(target)
    assert tags["IFD0:Orientation"] == 6
    assert tags["IFD0:Artist"] == "Jane Photographer"
    assert tags["IPTC:Keywords"] == ["portrait", "studio"]
    assert (
        load_image(target).params.icc_profile == load_image(jpeg_with_metadata).params.icc_profile
    )
    assert (report.width, report.height) == (320, 200)
    assert report.psnr > 40


def test_unprotected_previews_are_replaced(
    tmp_path: Path, exiftool: ExifTool, jpeg_with_metadata: Path
) -> None:
    target = tmp_path / "out" / "photo.jpg"
    report = protect_file(jpeg_with_metadata, target, ShiftProtector(), exiftool=exiftool)

    assert exiftool.preview_tags(target) == {EXIF_THUMBNAIL_TAG}
    assert report.metadata.thumbnail_regenerated
    assert "Photoshop:PhotoshopThumbnail" in report.metadata.removed_previews

    thumbnail = Image.open(io.BytesIO(exiftool.read_binary(target, EXIF_THUMBNAIL_TAG)))
    assert max(thumbnail.size) == 160
    # The original thumbnail was pure red; the new one shows the protected photo.
    expected = load_image(target).pixels.mean(axis=(0, 1))
    actual = np.asarray(thumbnail.convert("RGB"), np.float32).mean(axis=(0, 1)) / 255
    np.testing.assert_allclose(actual, expected, atol=0.03)


@pytest.mark.parametrize("policy", [DEFAULT_DATA_MINING_POLICY, DataMiningPolicy.PROHIBITED])
def test_data_mining_opt_out_is_written(
    tmp_path: Path, exiftool: ExifTool, jpeg_with_metadata: Path, policy: DataMiningPolicy
) -> None:
    target = tmp_path / "out" / "photo.jpg"
    protect_file(
        jpeg_with_metadata, target, get_protector("noop"), exiftool=exiftool, data_mining=policy
    )
    xmp = exiftool.run("-b", "-XMP", target.resolve()).decode()
    assert f"<plus:DataMining>http://ns.useplus.org/ldf/vocab/{policy.value}<" in xmp


def test_data_mining_opt_out_can_be_disabled(
    tmp_path: Path, exiftool: ExifTool, jpeg_with_metadata: Path
) -> None:
    target = tmp_path / "out" / "photo.jpg"
    protect_file(
        jpeg_with_metadata, target, get_protector("noop"), exiftool=exiftool, data_mining=None
    )
    assert "XMP-plus:DataMining" not in exiftool.read_tags(target)


def test_protector_output_is_written(
    tmp_path: Path, exiftool: ExifTool, jpeg_with_metadata: Path
) -> None:
    target = tmp_path / "out" / "photo.jpg"
    report = protect_file(jpeg_with_metadata, target, ShiftProtector(), exiftool=exiftool)

    original = load_image(jpeg_with_metadata).pixels
    written = load_image(target).pixels
    assert written.shape == original.shape
    np.testing.assert_allclose(written.mean(), np.clip(original + 0.1, 0, 1).mean(), atol=0.01)
    assert report.psnr < 30


def test_tiff_16bit_keeps_pixels_and_metadata(
    tmp_path: Path, exiftool: ExifTool, red_thumbnail: Path
) -> None:
    source = make_tiff(tmp_path / "photo.tif", dtype=np.uint16, compression="lzw")
    add_metadata(exiftool, source, thumbnail_source=None)
    exiftool.run(
        "-q", "-overwrite_original", f"-PhotoshopThumbnail<={red_thumbnail}", source.resolve()
    )
    target = tmp_path / "out" / "photo.tif"

    report = protect_file(source, target, get_protector("noop"), exiftool=exiftool)

    assert metadata_differences(exiftool, source, target) == {}
    assert exiftool.preview_tags(target) == set()
    assert report.psnr == float("inf")
    np.testing.assert_array_equal(load_image(target).quantized(), load_image(source).quantized())


def test_refuses_to_overwrite_source(exiftool: ExifTool, jpeg_with_metadata: Path) -> None:
    with pytest.raises(PhotoPreparationError, match="overwrite"):
        protect_file(
            jpeg_with_metadata, jpeg_with_metadata, get_protector("noop"), exiftool=exiftool
        )


def test_failure_leaves_no_partial_output(
    tmp_path: Path, exiftool: ExifTool, jpeg_with_metadata: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="shape"):
        protect_file(jpeg_with_metadata, out / "photo.jpg", BrokenProtector(), exiftool=exiftool)
    assert list(out.iterdir()) == []


def test_output_keeps_source_permissions(
    tmp_path: Path, exiftool: ExifTool, jpeg_with_metadata: Path
) -> None:
    jpeg_with_metadata.chmod(0o644)
    target = tmp_path / "out" / "photo.jpg"
    protect_file(jpeg_with_metadata, target, get_protector("noop"), exiftool=exiftool)
    assert target.stat().st_mode & 0o777 == 0o644
