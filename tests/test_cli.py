# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import make_jpeg, make_tiff
from typer.testing import CliRunner

from photo_preparation.cli import app
from photo_preparation.metadata import ExifTool

pytestmark = pytest.mark.exiftool
runner = CliRunner()


@pytest.fixture
def photo_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "photos"
    directory.mkdir()
    make_jpeg(directory / "a.jpg")
    make_tiff(directory / "b.TIF", dtype=np.uint8, compression="lzw")
    (directory / "notes.txt").write_text("ignored")
    return directory


def test_protect_directory(tmp_path: Path, exiftool: ExifTool, photo_dir: Path) -> None:
    out = tmp_path / "out"
    result = runner.invoke(app, ["protect", str(photo_dir), "-o", str(out), "--method", "noop"])

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == ["a.jpg", "b.TIF"]
    assert result.output.count("ok ") == 2


def test_existing_output_is_skipped_without_overwrite(
    tmp_path: Path, exiftool: ExifTool, photo_dir: Path
) -> None:
    out = tmp_path / "out"
    runner.invoke(app, ["protect", str(photo_dir / "a.jpg"), "-o", str(out), "--method", "noop"])

    skipped = runner.invoke(
        app, ["protect", str(photo_dir / "a.jpg"), "-o", str(out), "--method", "noop"]
    )
    assert skipped.exit_code == 1
    assert "use --overwrite" in skipped.output

    replaced = runner.invoke(
        app,
        ["protect", str(photo_dir / "a.jpg"), "-o", str(out), "--method", "noop", "--overwrite"],
    )
    assert replaced.exit_code == 0, replaced.output


def test_unsupported_file_fails_but_others_continue(
    tmp_path: Path, exiftool: ExifTool, photo_dir: Path
) -> None:
    bogus = photo_dir / "fake.jpg"
    bogus.write_bytes(b"not an image")
    result = runner.invoke(
        app, ["protect", str(photo_dir), "-o", str(tmp_path / "out"), "--method", "noop"]
    )

    assert result.exit_code == 1
    assert "error  " in result.output and "fake.jpg" in result.output
    assert result.output.count("ok ") == 2


def test_unknown_method_is_rejected(tmp_path: Path, photo_dir: Path) -> None:
    result = runner.invoke(
        app, ["protect", str(photo_dir), "-o", str(tmp_path / "out"), "--method", "magic"]
    )
    assert result.exit_code != 0
    assert "unknown method" in result.output


def test_methods_lists_noop() -> None:
    result = runner.invoke(app, ["methods"])
    assert result.exit_code == 0
    assert "noop" in result.output
