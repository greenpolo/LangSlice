"""The image-model border route's core half.

The model transport is :mod:`langslice.providers.image_calls`.
"""

from __future__ import annotations

from langslice.core.fits.trace.request import (
    BorderTraceRequest,
    GeneratedSegmentation,
    ImageModel,
)

__all__ = [
    "BorderTraceRequest",
    "GeneratedSegmentation",
    "ImageModel",
]
