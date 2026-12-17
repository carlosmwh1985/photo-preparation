# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TIFF reading and writing that keeps the source's layout and compression.

Only single-image 8- and 16-bit RGB or grayscale TIFFs are supported, with
optional extra channels (e.g. alpha) that are passed through unchanged.
Multi-page files and files with sub-IFDs are rejected: their extra images are
usually reduced-size previews, i.e. unprotected copies of the photo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from tifffile import COMPRESSION, PHOTOMETRIC, PLANARCONFIG, PREDICTOR

from photo_preparation.errors import UnsupportedImageError
from photo_preparation.image_io.model import ImageData, ImageFormat, TiffParams, to_float

_COLOUR_CHANNELS = {PHOTOMETRIC.RGB: 3, PHOTOMETRIC.MINISBLACK: 1}
_SUPPORTED_DTYPES = {np.dtype(np.uint8), np.dtype(np.uint16)}
# Lossless codecs only: re-encoding a lossy TIFF would add a second generation loss.
_SUPPORTED_COMPRESSION = {
    COMPRESSION.NONE,
    COMPRESSION.LZW,
    COMPRESSION.ADOBE_DEFLATE,
    COMPRESSION.DEFLATE,
    COMPRESSION.PACKBITS,
    COMPRESSION.ZSTD,
}
_ICC_PROFILE_TAG = 34675


def read_tiff(path: Path) -> ImageData:
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) != 1:
            raise UnsupportedImageError(
                f"{path}: multi-page TIFF ({len(tif.pages)} pages) is not supported"
            )
        page = tif.pages[0]
        if not isinstance(page, tifffile.TiffPage):
            raise UnsupportedImageError(f"{path}: unreadable TIFF page")
        if page.subifds:
            raise UnsupportedImageError(f"{path}: TIFF with sub-IFDs is not supported")
        _check_supported(path, page)

        array = page.asarray()
        if page.planarconfig == PLANARCONFIG.SEPARATE and array.ndim == 3:
            array = np.moveaxis(array, 0, -1)
        if array.ndim == 2:
            array = array[:, :, np.newaxis]

        tags = page.tags
        resolution = None
        if "XResolution" in tags and "YResolution" in tags:
            resolution = (tuple(tags["XResolution"].value), tuple(tags["YResolution"].value))
        icc_tag = tags.get(_ICC_PROFILE_TAG)
        params = TiffParams(
            byteorder=tif.byteorder,
            bigtiff=tif.is_bigtiff,
            photometric=int(page.photometric),
            planarconfig=int(page.planarconfig),
            compression=int(page.compression),
            predictor=int(page.predictor),
            rowsperstrip=None if page.is_tiled else page.rowsperstrip,
            tile=(page.tilelength, page.tilewidth) if page.is_tiled else None,
            extrasamples=tuple(int(sample) for sample in page.extrasamples),
            resolution=resolution,
            resolutionunit=int(tags["ResolutionUnit"].value) if "ResolutionUnit" in tags else None,
            icc_profile=bytes(icc_tag.value) if icc_tag is not None else None,
        )

    colour = _COLOUR_CHANNELS[PHOTOMETRIC(params.photometric)]
    extra = array[:, :, colour:].copy() if array.shape[2] > colour else None
    return ImageData(
        format=ImageFormat.TIFF,
        pixels=to_float(array[:, :, :colour]),
        dtype=array.dtype,
        params=params,
        extra=extra,
    )


def write_tiff(image: ImageData, path: Path) -> None:
    params = image.params
    if not isinstance(params, TiffParams):
        raise TypeError("write_tiff needs TiffParams")

    array = image.quantized()
    if image.extra is not None:
        array = np.concatenate([array, image.extra], axis=2)
    planar = PLANARCONFIG(params.planarconfig)
    if array.shape[2] == 1:
        array = array[:, :, 0]
    elif planar == PLANARCONFIG.SEPARATE:
        array = np.moveaxis(array, -1, 0)

    with tifffile.TiffWriter(path, byteorder=params.byteorder, bigtiff=params.bigtiff) as tif:
        tif.write(
            array,
            photometric=PHOTOMETRIC(params.photometric),
            planarconfig=planar,
            compression=COMPRESSION(params.compression),
            predictor=PREDICTOR(params.predictor),
            extrasamples=params.extrasamples or None,
            iccprofile=params.icc_profile,
            # rowsperstrip is None for tiled images, tile is None for striped ones.
            tile=params.tile,
            rowsperstrip=params.rowsperstrip,
            resolution=params.resolution,
            resolutionunit=params.resolutionunit,
            # Keep tifffile from adding its own ImageDescription and Software tags.
            metadata=None,
            software=False,
        )


def _check_supported(path: Path, page: tifffile.TiffPage) -> None:
    try:
        photometric = PHOTOMETRIC(page.photometric)
    except ValueError:
        photometric = None
    if photometric not in _COLOUR_CHANNELS:
        raise UnsupportedImageError(
            f"{path}: TIFF photometric {page.photometric!r} is not supported (RGB or grayscale)"
        )
    if page.dtype not in _SUPPORTED_DTYPES:
        raise UnsupportedImageError(
            f"{path}: TIFF sample type {page.dtype} is not supported (8- or 16-bit integer)"
        )
    if page.compression not in _SUPPORTED_COMPRESSION:
        raise UnsupportedImageError(
            f"{path}: TIFF compression {page.compression!r} is not supported (lossless codecs only)"
        )
    if page.predictor not in (PREDICTOR.NONE, PREDICTOR.HORIZONTAL):
        raise UnsupportedImageError(f"{path}: TIFF predictor {page.predictor!r} is not supported")
