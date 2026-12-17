# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exceptions raised by photo_preparation."""


class PhotoPreparationError(Exception):
    """Base class for all errors of this package."""


class UnsupportedImageError(PhotoPreparationError):
    """The file is not an image this tool can process faithfully."""


class MetadataError(PhotoPreparationError):
    """Metadata could not be transferred or verified."""


class ExifToolNotFoundError(MetadataError):
    """The exiftool binary is not installed or not on PATH."""
