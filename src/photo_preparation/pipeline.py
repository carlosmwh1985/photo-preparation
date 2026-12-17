# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Protect one file: load, perturb, save in the same format, transfer metadata."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photo_preparation.errors import PhotoPreparationError
from photo_preparation.image_io import ImageFormat, load_image, save_image
from photo_preparation.image_io.thumbnail import make_exif_thumbnail
from photo_preparation.metadata import (
    DEFAULT_DATA_MINING_POLICY,
    DataMiningPolicy,
    ExifTool,
    MetadataResult,
)
from photo_preparation.methods import Protector


@dataclass
class ProtectionReport:
    source: Path
    target: Path
    format: ImageFormat
    width: int
    height: int
    method: str
    # PSNR in dB of the written file against the source; inf when identical.
    psnr: float
    source_bytes: int
    target_bytes: int
    metadata: MetadataResult


def protect_file(
    source: Path,
    target: Path,
    protector: Protector,
    *,
    exiftool: ExifTool | None = None,
    data_mining: DataMiningPolicy | None = DEFAULT_DATA_MINING_POLICY,
) -> ProtectionReport:
    """Write a protected copy of ``source`` to ``target``.

    ``target`` is written atomically: it either holds a fully protected file
    with its metadata, or is left untouched.
    """
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise PhotoPreparationError(f"{source}: refusing to overwrite the source file")
    exiftool = exiftool or ExifTool()

    original = load_image(source)
    protected = original.with_pixels(protector.protect(original.pixels))

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=target.suffix, dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        save_image(protected, temporary)
        metadata = exiftool.transfer(
            source,
            temporary,
            thumbnail=make_exif_thumbnail(protected),
            data_mining=data_mining,
        )
        written = load_image(temporary)
        # mkstemp creates the file as 0600; give it the source's permissions.
        os.chmod(temporary, source.stat().st_mode & 0o777)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)

    return ProtectionReport(
        source=source,
        target=target,
        format=original.format,
        width=original.width,
        height=original.height,
        method=protector.name,
        psnr=psnr(original.quantized(), written.quantized(), original.max_value),
        source_bytes=source.stat().st_size,
        target_bytes=target.stat().st_size,
        metadata=metadata,
    )


def psnr(reference: np.ndarray, test: np.ndarray, max_value: int) -> float:
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(max_value**2 / mse)
