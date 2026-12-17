# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""JPEG reading and writing that keeps the source's encoder settings.

Re-encoding with the original quantization tables and chroma subsampling keeps
the visual quality and file size close to the source. Metadata (EXIF, IPTC,
XMP) is not handled here; see :mod:`photo_preparation.metadata`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin

from photo_preparation.errors import UnsupportedImageError
from photo_preparation.image_io.model import ImageData, ImageFormat, JpegParams, to_float

_SUPPORTED_MODES = {"RGB", "L"}


def read_jpeg(path: Path) -> ImageData:
    with Image.open(path) as image:
        if not isinstance(image, JpegImagePlugin.JpegImageFile):
            raise UnsupportedImageError(f"{path}: not a JPEG file")
        if image.mode not in _SUPPORTED_MODES:
            raise UnsupportedImageError(
                f"{path}: JPEG colour mode {image.mode} is not supported "
                f"(supported: {', '.join(sorted(_SUPPORTED_MODES))})"
            )
        image.load()
        sampling = JpegImagePlugin.get_sampling(image)
        params = JpegParams(
            qtables={index: list(table) for index, table in image.quantization.items()},
            subsampling=sampling if image.mode == "RGB" and sampling >= 0 else None,
            progressive=bool(image.info.get("progressive") or image.info.get("progression")),
            dpi=_dpi(image.info.get("dpi")),
            icc_profile=image.info.get("icc_profile") or None,
        )
        array = np.asarray(image)

    if array.ndim == 2:
        array = array[:, :, np.newaxis]
    return ImageData(
        format=ImageFormat.JPEG,
        pixels=to_float(array),
        dtype=np.dtype(np.uint8),
        params=params,
    )


def write_jpeg(image: ImageData, path: Path) -> None:
    params = image.params
    if not isinstance(params, JpegParams):
        raise TypeError("write_jpeg needs JpegParams")
    array = image.quantized()
    pil_image = Image.fromarray(array[:, :, 0] if array.shape[2] == 1 else array)

    options: dict[str, object] = {
        "qtables": params.qtables,
        "progressive": params.progressive,
        # Only rebuilds the Huffman tables: lossless, and offsets part of the
        # size increase caused by the added perturbation.
        "optimize": True,
    }
    if params.subsampling is not None:
        options["subsampling"] = params.subsampling
    if params.icc_profile:
        options["icc_profile"] = params.icc_profile
    if params.dpi:
        options["dpi"] = params.dpi
    pil_image.save(path, format="JPEG", **options)


def _dpi(value: object) -> tuple[float, float] | None:
    if isinstance(value, tuple) and len(value) == 2:
        return float(value[0]), float(value[1])
    return None
