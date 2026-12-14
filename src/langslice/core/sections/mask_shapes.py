"""Masks drawn from shapes: polygons, brush strokes, growing and shrinking by
a distance, and the hatch a picture shows a mask with.

Everything here is on one pixel grid and knows nothing of sections or atlases:
the caller carries points onto the grid first and turns micrometres into
pixels with the grid's own pixel size.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Hatch:
    """How a picture shows a mask: diagonal lines ``width_px`` wide every
    ``spacing_px``, in ``colour`` laid over the picture at ``alpha``."""

    colour: tuple[int, int, int] = (255, 64, 64)
    spacing_px: int = 7
    width_px: int = 2
    alpha: float = 0.75


HATCH = Hatch()


def polygon_mask(shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
    """``(rows, cols)`` bool: inside the polygon of ``(N, 2)`` ``[x, y]``
    pixel vertices (three at least)."""
    vertices = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(vertices) < 3 or not np.isfinite(vertices).all():
        raise ValueError("a polygon has three finite [x, y] vertices at least")
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(canvas, [np.round(vertices).astype(np.int32)], 1)
    return canvas > 0


def strokes_of(strokes: Any) -> list[np.ndarray]:
    """Brush strokes as a list of ``(N, 2)`` ``[x, y]`` arrays: one array of
    points is one stroke, a list of them several."""
    held = np.asarray(strokes, dtype=object) if isinstance(strokes, list) else strokes
    if isinstance(held, np.ndarray) and held.dtype != object:
        values = np.asarray(held, dtype=np.float64)
        if values.ndim == 2 and values.shape[1] == 2:
            return [values]
        if values.ndim == 3 and values.shape[2] == 2:
            return list(values)
    out = [np.asarray(stroke, dtype=np.float64).reshape(-1, 2) for stroke in strokes]
    if not out:
        raise ValueError("give one stroke at least: (N, 2) [x, y] points")
    return out


def brush_mask(
    shape: tuple[int, int], strokes: Sequence[np.ndarray], radius_px: float
) -> np.ndarray:
    """``(rows, cols)`` bool: every pixel within *radius_px* of a brush stroke
    (each stroke a polyline of ``[x, y]`` pixels; one point is a dab)."""
    if not np.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("the brush radius is a positive distance")
    canvas = np.zeros(shape, dtype=np.uint8)
    radius = max(1, int(round(radius_px)))
    for stroke in strokes:
        points = np.round(np.asarray(stroke, dtype=np.float64)).astype(np.int32)
        if not len(points):
            continue
        for x, y in points:
            cv2.circle(canvas, (int(x), int(y)), radius, 1, thickness=-1)
        if len(points) > 1:
            cv2.polylines(canvas, [points], isClosed=False, color=1, thickness=2 * radius + 1)
    return canvas > 0


def disk(radius_px: float) -> np.ndarray:
    """The disk every mask is widened, narrowed or opened by: ``uint8``, one
    inside, a square of side ``2 * round(radius_px) + 1``."""
    side = 2 * int(round(radius_px)) + 1
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)), dtype=np.uint8)


def grown(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """*mask* (bool or weights in 0..1) widened by a disk of *radius_px*
    (float32); a negative radius shrinks it, one under half a pixel leaves it
    as it is."""
    values = np.asarray(mask, dtype=np.float32)
    if abs(radius_px) < 0.5:
        return values
    shape = disk(max(1.0, abs(radius_px)))
    if radius_px > 0:
        return np.asarray(cv2.dilate(values, shape), dtype=np.float32)
    return np.asarray(cv2.erode(values, shape), dtype=np.float32)


def hatched(image: Image.Image, mask: np.ndarray, hatch: Hatch = HATCH) -> Image.Image:
    """A copy of *image* with *hatch* lines where *mask* is set (the mask on
    the image's own grid)."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    held = np.asarray(mask, dtype=bool)
    rows, cols = np.indices(held.shape)
    lines = held & (((rows + cols) % hatch.spacing_px) < hatch.width_px)
    ink = np.asarray(hatch.colour, dtype=np.float32)
    pixels[lines] = pixels[lines] * (1.0 - hatch.alpha) + ink * hatch.alpha
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
