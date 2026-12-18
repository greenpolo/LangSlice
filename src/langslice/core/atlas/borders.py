"""Atlas annotation contours and the native pixel scale."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, cast

import cv2
import numpy as np

from langslice.core.atlas.levels import labels_at
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.sampling import ANNOTATION, atlas_key
from langslice.core.space import Plane
from langslice.runtime.machine import memory_scaled

__all__ = [
    "atlas_um_per_px",
    "is_dark_background",
    "region_contours",
    "region_outlines",
]

HIGHLIGHT_WIDTH = 2.0
OUTLINE_CACHE_BASE = 64
_outline_cache: OrderedDict[tuple[Any, ...], tuple[np.ndarray, ...]] = OrderedDict()
_outline_lock = threading.RLock()


def atlas_um_per_px(atlas: Any) -> float:
    """Micrometres per pixel of an atlas render at native resolution."""
    return float(max(atlas.resolution))


def is_dark_background(image: Any) -> bool:
    """True for fluorescence-style canvases, False for light brightfield; line and
    text colors flip on this.
    """
    from PIL import Image

    if isinstance(image, Image.Image):
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
        gray = arr if arr.ndim == 2 else cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return float(np.median(gray)) < 110.0


def _smooth_closed(points: np.ndarray, window: int) -> np.ndarray:
    """Circular moving average over a closed polygon's vertices."""
    count = len(points)
    if window < 3 or count < 2 * window:
        return points
    half = window // 2
    kernel = np.ones(2 * half + 1) / float(2 * half + 1)
    extended = np.concatenate([points[-half:], points, points[:half]])
    return np.stack(
        [np.convolve(extended[:, axis], kernel, mode="valid") for axis in (0, 1)],
        axis=1,
    )


def _on_pixel_edges(contour: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """*contour* moved half a pixel outward, onto the edges it shares with its neighbours."""
    points = contour.astype(np.float64)
    if len(points) < 3:
        return points
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    length = np.hypot(normal[:, 0], normal[:, 1])
    normal = np.divide(
        normal, length[:, None], out=np.zeros_like(normal), where=length[:, None] > 0
    )
    rows, cols = mask.shape
    probe = np.rint(points + normal).astype(np.int64)
    inside = mask[np.clip(probe[:, 1], 0, rows - 1), np.clip(probe[:, 0], 0, cols - 1)] > 0
    outward = 1.0 if inside.mean() <= 0.5 else -1.0
    return points + 0.5 * outward * normal


def region_contours(
    labels: np.ndarray,
    *,
    smooth_window: int = 9,
    min_area_px: float = 24.0,
) -> dict[int, list[np.ndarray]]:
    """Smoothed outlines per region id, as float ``(N, 2)`` x/y polygons, hole
    boundaries included.

    Region id 0 is background and never traced. Components smaller than
    *min_area_px* are dropped.
    """
    from scipy import ndimage

    ids = np.union1d(np.array([0], dtype=labels.dtype), np.unique(labels))
    compact = np.searchsorted(ids, labels).astype(np.int32)
    boxes = ndimage.find_objects(compact)

    out: dict[int, list[np.ndarray]] = {}
    for index, box in enumerate(boxes):
        uid = int(ids[index + 1])
        if box is None or uid == 0:
            continue
        rows, cols = box
        sub = np.pad((labels[rows, cols] == uid).astype(np.uint8), 1)
        contours, _ = cv2.findContours(sub, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        offset = np.array([cols.start - 1, rows.start - 1], dtype=np.float64)
        polys = [
            _smooth_closed(_on_pixel_edges(contour.reshape(-1, 2), sub) + offset, smooth_window)
            for contour in contours
            if cv2.contourArea(contour) >= min_area_px
        ]
        if polys:
            out[uid] = polys
    return out


def region_outlines(
    atlas: Any,
    position_mm: float,
    *,
    depth: int,
    plane: Plane = "coronal",
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    smooth_window: int = 9,
    min_area_px: float = 24.0,
) -> list[np.ndarray]:
    """Polylines of every region at ontology *depth*, in atlas-native pixels.

    The outlines of the planes drawn lately are kept for the atlas object, as read-only
    arrays: a section is looked at again, and zoomed into, far more often than it is moved
    to another plane, and tracing a plane's regions is a tenth of drawing its picture.
    """
    asked = (
        float(position_mm),
        type(depth),
        depth,
        str(plane),
        float(pitch_deg),
        float(yaw_deg),
        smooth_window,
        float(min_area_px),
    )
    try:
        key = atlas_key(cast("dict[Any, Any]", _outline_cache), _outline_lock, atlas, *asked)
        hash(key)
    except TypeError:
        return list(
            _traced(
                atlas, position_mm, depth, plane, pitch_deg, yaw_deg, smooth_window, min_area_px
            )
        )
    with _outline_lock:
        kept = _outline_cache.get(key)
        if kept is not None:
            _outline_cache.move_to_end(key)
    if kept is None:
        kept = _traced(
            atlas, position_mm, depth, plane, pitch_deg, yaw_deg, smooth_window, min_area_px
        )
        for poly in kept:
            poly.setflags(write=False)
        with _outline_lock:
            _outline_cache[key] = kept
            while len(_outline_cache) > memory_scaled(OUTLINE_CACHE_BASE):
                _outline_cache.popitem(last=False)
    return list(kept)


def _traced(
    atlas: Any,
    position_mm: float,
    depth: int,
    plane: Plane,
    pitch_deg: float,
    yaw_deg: float,
    smooth_window: int,
    min_area_px: float,
) -> tuple[np.ndarray, ...]:
    labels = AtlasPlanes.at(atlas, plane, position_mm, pitch_deg, yaw_deg).sample(ANNOTATION)
    contours = region_contours(
        labels_at(labels, atlas, depth), smooth_window=smooth_window, min_area_px=min_area_px
    )
    return tuple(poly for _uid, polys in sorted(contours.items()) for poly in polys)
