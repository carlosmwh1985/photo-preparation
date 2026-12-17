# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""EXIF thumbnail generation from protected pixels."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from photo_preparation.image_io.model import ImageData

# EXIF 2.3 recommends 160x120; the whole APP1 segment must stay under 64 KiB.
THUMBNAIL_SIZE = (160, 160)


def make_exif_thumbnail(image: ImageData) -> bytes:
    """JPEG thumbnail in the image's stored orientation, like the main image."""
    array = np.clip(np.rint(image.pixels * 255), 0, 255).astype(np.uint8)
    pil_image = Image.fromarray(array[:, :, 0] if array.shape[2] == 1 else array)
    pil_image.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()
