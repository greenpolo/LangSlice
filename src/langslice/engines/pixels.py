"""Pixel work the in-tree engines share: area averaging, the placed atlas outline, the slide's
level and colour, and sampling an image at points.

STalign, emlddmm and SPOmiAlign each read a section on its fit grid
(:class:`~langslice.job.section.FitFrame`) and put it, or the atlas, on a grid of their own.
"""

from __future__ import annotations

import cv2
import numpy as np

from langslice.core.maps.section_maps import point_rows
from langslice.job.section import FitFrame


def area_average(image: np.ndarray, factor: float) -> tuple[np.ndarray, tuple[float, float]]:
    """Average an image down by an area factor, never up.

    Returns ``(image, (sx, sy))``: down pixel ``k`` sits at original pixel ``(k + 0.5) * s - 0.5``.
    """
    h, w = image.shape[:2]
    if factor <= 1.0:
        return image, (1.0, 1.0)
    wd, hd = max(1, round(w / factor)), max(1, round(h / factor))
    return cv2.resize(image, (wd, hd), interpolation=cv2.INTER_AREA), (w / wd, h / hd)


def placed_matrix(frame: FitFrame) -> np.ndarray:
    """The map from native atlas pixels to fit-grid pixels as placed (3 x 3): the inverse of
    ``frame.fit_to_native()``, or the unplaced one while the section has no transform.
    """
    return np.linalg.inv(frame.fit_to_native())


def border_pixels(image: np.ndarray) -> np.ndarray:
    return np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])


def slide_level(grey: np.ndarray) -> float:
    """The slide's brightness: the median of the image's border."""
    return float(np.median(border_pixels(grey)))


def slide_colour(stain: np.ndarray) -> tuple[float, ...]:
    """The slide's colour: the median of the image's border per channel."""
    return tuple(float(v) for v in np.median(border_pixels(stain), axis=0))


def placed_outline(frame: FitFrame, size: tuple[int, int]) -> np.ndarray:
    """True where the atlas's annotated plane, at the section's linear placement, covers a
    fit-grid pixel (*size* is ``(width, height)``).
    """
    inside = (frame.atlas["annotation"] > 0).astype(np.uint8)
    moved = cv2.warpAffine(inside, placed_matrix(frame)[:2], size, flags=cv2.INTER_NEAREST)
    return moved > 0


def sample_pixels(
    array: np.ndarray,
    points: np.ndarray,
    mode: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Read an image at ``(..., 2)`` ``(x, y)`` pixel *points*, edges replicated (*mode*: an
    OpenCV interpolation flag); the result has a trailing channel axis for a 3-D image.
    """
    shape = points.shape[:-1]
    flat = np.asarray(points, np.float32).reshape(-1, 2)
    xs, ys = point_rows(flat[:, 0]).astype(np.float32), point_rows(flat[:, 1]).astype(np.float32)
    channels = [array] if array.ndim == 2 else [array[..., c] for c in range(array.shape[2])]
    read = [
        cv2.remap(
            np.ascontiguousarray(plane, dtype=np.float32),
            xs,
            ys,
            mode,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(-1)[: len(flat)]
        for plane in channels
    ]
    if array.ndim == 3:
        return np.stack(read, -1).reshape(*shape, len(read))
    return read[0].reshape(shape)
