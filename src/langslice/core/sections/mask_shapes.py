"""Masks grown or shrunk by a disk, and hatched onto a picture.

Everything here is on one pixel grid and knows nothing of sections or atlases:
the caller carries points onto the grid first and turns micrometres into pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Hatch:
    """How a picture shows a mask: diagonal lines of ``width_px``, ``spacing_px`` apart."""

    colour: tuple[int, int, int] = (255, 64, 64)
    spacing_px: int = 7
    width_px: int = 2
    alpha: float = 0.75


HATCH = Hatch()


def disk(radius_px: float) -> np.ndarray:
    """The ``uint8`` disk masks are widened or narrowed by, of side ``2 * round(radius_px) + 1``."""
    side = 2 * round(radius_px) + 1
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)), dtype=np.uint8)


def grown(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """*mask* (bool or weights) widened by a disk of *radius_px* (float32); negative shrinks it.
    A radius past the mask's diagonal acts as the diagonal, which already reaches every pixel."""
    values = np.asarray(mask, dtype=np.float32)
    if abs(radius_px) < 0.5:
        return values
    diagonal_px = float(np.hypot(*values.shape[:2])) + 1.0
    shape = disk(min(max(1.0, abs(radius_px)), diagonal_px))
    if radius_px > 0:
        return np.asarray(cv2.dilate(values, shape), dtype=np.float32)
    return np.asarray(cv2.erode(values, shape), dtype=np.float32)


def hatched(image: Image.Image, mask: np.ndarray, hatch: Hatch = HATCH) -> Image.Image:
    """A copy of *image* with *hatch* lines where *mask* (on the image's grid) is set."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    held = np.asarray(mask, dtype=bool)
    rows, cols = np.indices(held.shape)
    lines = held & (((rows + cols) % hatch.spacing_px) < hatch.width_px)
    ink = np.asarray(hatch.colour, dtype=np.float32)
    pixels[lines] = pixels[lines] * (1.0 - hatch.alpha) + ink * hatch.alpha
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
