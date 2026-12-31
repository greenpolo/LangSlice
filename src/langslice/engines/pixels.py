"""Pixel work the in-tree engines share: the slide's colour and sampling an image at points.

SPOmiAlign reads a section on its fixed image grid (``section.image(name)``) and puts it, or
the atlas, on a grid of its own.
"""

from __future__ import annotations

import cv2
import numpy as np

POINT_ROW = 1024


def point_rows(values: np.ndarray) -> np.ndarray:
    """A 1-D array of point coordinates laid out as rows of :data:`POINT_ROW` (the
    last padded with its last value), for a 2-D sampler; ``[:n]`` of the
    result's ravel gives the points back.
    """
    flat = np.ravel(np.asarray(values, dtype=np.float64))
    pad = (-len(flat)) % POINT_ROW if len(flat) > POINT_ROW else 0
    if pad:
        flat = np.concatenate([flat, np.full(pad, flat[-1])])
    return flat.reshape(-1, min(len(flat), POINT_ROW) or 1)


def border_pixels(image: np.ndarray) -> np.ndarray:
    return np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])


def slide_colour(stain: np.ndarray) -> tuple[float, ...]:
    """The slide's colour: the median of the image's border per channel."""
    return tuple(float(v) for v in np.median(border_pixels(stain), axis=0))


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
