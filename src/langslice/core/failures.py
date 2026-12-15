"""The failures LangSlice expects from work that is not its own."""

from __future__ import annotations

import cv2
from PIL import Image

IMAGE_FAILURES: tuple[type[Exception], ...] = (
    ArithmeticError,
    LookupError,
    MemoryError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    cv2.error,
    Image.DecompressionBombError,
)
ENGINE_FAILURES: tuple[type[Exception], ...] = (
    *IMAGE_FAILURES,
    AssertionError,
    AttributeError,
    ImportError,
)
