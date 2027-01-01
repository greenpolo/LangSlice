"""The failures LangSlice expects from work that is not its own: an image library reading a file
(:data:`IMAGE_FAILURES`) and an engine (:data:`ENGINE_FAILURES`: those, CUDA's ``RuntimeError``
and a missing optional engine's ``ImportError``). A programming error is never among them."""

from __future__ import annotations

import cv2
from PIL import Image

IMAGE_FAILURES: tuple[type[Exception], ...] = (
    OSError,
    ValueError,
    MemoryError,
    cv2.error,
    Image.DecompressionBombError,
)
ENGINE_FAILURES: tuple[type[Exception], ...] = (*IMAGE_FAILURES, RuntimeError, ImportError)
