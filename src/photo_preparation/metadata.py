# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Metadata transfer with exiftool.

All EXIF, IPTC and XMP metadata is copied from the source to the protected
file. Embedded previews (EXIF thumbnail, Photoshop thumbnail, maker-note
previews) are unprotected copies of the photo, so they are removed; the EXIF
thumbnail is then replaced with one made from the protected pixels.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from photo_preparation.errors import ExifToolNotFoundError, MetadataError

EXIF_THUMBNAIL_TAG = "IFD1:ThumbnailImage"


class DataMiningPolicy(StrEnum):
    """IPTC PLUS ``DataMining`` values (http://ns.useplus.org/ldf/vocab/)."""

    PROHIBITED = "DMI-PROHIBITED"
    PROHIBITED_EXCEPT_SEARCH_ENGINE_INDEXING = "DMI-PROHIBITED-EXCEPTSEARCHENGINEINDEXING"
    PROHIBITED_AI_ML_TRAINING = "DMI-PROHIBITED-AIMLTRAINING"
    PROHIBITED_GEN_AI_ML_TRAINING = "DMI-PROHIBITED-GENAIMLTRAINING"


DEFAULT_DATA_MINING_POLICY = DataMiningPolicy.PROHIBITED_EXCEPT_SEARCH_ENGINE_INDEXING


@dataclass
class MetadataResult:
    removed_previews: list[str] = field(default_factory=list)
    thumbnail_regenerated: bool = False
    maker_notes_removed: bool = False
    data_mining: DataMiningPolicy | None = None


class ExifTool:
    """Thin wrapper around the exiftool command line program."""

    def __init__(self, executable: str = "exiftool") -> None:
        resolved = shutil.which(executable)
        if resolved is None:
            raise ExifToolNotFoundError(
                f"'{executable}' not found. Install it, e.g. 'sudo apt install "
                "libimage-exiftool-perl' (Debian/Ubuntu) or see https://exiftool.org"
            )
        self.executable = resolved

    def run(self, *args: str | Path) -> bytes:
        # Paths are always passed absolute so that a file name can never be
        # mistaken for an option.
        command = [self.executable, *(str(arg) for arg in args)]
        completed = subprocess.run(command, capture_output=True, check=False)
        if completed.returncode != 0:
            message = completed.stderr.decode(errors="replace").strip()
            raise MetadataError(f"exiftool failed ({completed.returncode}): {message}")
        return completed.stdout

    def read_tags(self, path: Path) -> dict[str, object]:
        """All tags as ``{"Group1:Tag": value}`` with raw (numeric) values."""
        output = self.run("-j", "-a", "-G1", "-n", "-b", _absolute(path))
        return json.loads(output)[0]

    def preview_tags(self, path: Path) -> set[str]:
        output = self.run("-j", "-a", "-G1", "-preview:all", _absolute(path))
        return {key for key in json.loads(output)[0] if key != "SourceFile"}

    def read_binary(self, path: Path, tag: str) -> bytes:
        return self.run("-b", f"-{tag}", _absolute(path))

    def transfer(
        self,
        source: Path,
        target: Path,
        *,
        thumbnail: bytes | None,
        data_mining: DataMiningPolicy | None,
    ) -> MetadataResult:
        """Copy metadata from ``source`` into ``target`` (modified in place).

        ``thumbnail`` replaces the EXIF thumbnail if the source had one.
        Raises :class:`MetadataError` if an unprotected preview would remain.
        """
        source, target = _absolute(source), _absolute(target)
        result = MetadataResult()
        source_previews = self.preview_tags(source)

        self.run("-q", "-m", "-overwrite_original", "-TagsFromFile", source, "-all:all", target)

        previews = self.preview_tags(target)
        if previews:
            self.run("-q", "-m", "-overwrite_original", "-preview:all=", target)
            previews = self.preview_tags(target)
        if previews:
            # Some maker-note previews can't be deleted individually.
            self.run("-q", "-m", "-overwrite_original", "-MakerNotes:all=", target)
            result.maker_notes_removed = True
            previews = self.preview_tags(target)
        if previews:
            raise MetadataError(f"{target}: could not remove embedded previews {sorted(previews)}")
        result.removed_previews = sorted(source_previews)

        if thumbnail is not None and EXIF_THUMBNAIL_TAG in source_previews:
            with tempfile.NamedTemporaryFile(suffix=".jpg") as file:
                file.write(thumbnail)
                file.flush()
                self.run("-q", "-m", "-overwrite_original", f"-ThumbnailImage<={file.name}", target)
            result.thumbnail_regenerated = True

        if data_mining is not None:
            self.run(
                "-q",
                "-m",
                "-overwrite_original",
                f"-XMP-plus:DataMining#={data_mining.value}",
                target,
            )
            result.data_mining = data_mining

        self._verify(target, thumbnail if result.thumbnail_regenerated else None, data_mining)
        return result

    def _verify(
        self, target: Path, thumbnail: bytes | None, data_mining: DataMiningPolicy | None
    ) -> None:
        previews = self.preview_tags(target)
        expected = {EXIF_THUMBNAIL_TAG} if thumbnail is not None else set()
        if previews != expected:
            raise MetadataError(f"{target}: unexpected embedded previews {sorted(previews)}")
        if thumbnail is not None and self.read_binary(target, EXIF_THUMBNAIL_TAG) != thumbnail:
            raise MetadataError(f"{target}: EXIF thumbnail was not replaced")
        if data_mining is not None:
            written = self.run("-s3", "-n", "-XMP-plus:DataMining", target).decode().strip()
            if not written.endswith(data_mining.value):
                raise MetadataError(f"{target}: data-mining opt-out was not written ({written!r})")


def _absolute(path: Path) -> Path:
    return Path(path).resolve()
