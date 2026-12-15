"""Atlas geometry both methods draw from: annotation slices and contours.

``linear`` and ``nonlinear`` draw their region lines from the same annotation,
so the two methods agree about where a boundary is.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from langslice.core.atlas.levels import labels_at
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.space import Plane

__all__ = [
    "atlas_um_per_px",
    "is_dark_background",
    "placed_border_coverage",
    "region_boundaries",
    "region_contours",
    "smooth_owner_map",
    "stroke_boundaries",
    "supersampled_positions",
    "region_outlines",
]

HIGHLIGHT_WIDTH = 2.0


def atlas_um_per_px(atlas: Any) -> float:
    """Micrometres per pixel of an atlas render at native resolution."""
    return float(max(atlas.resolution))


def placed_border_coverage(
    labels: np.ndarray,
    atlas_to_image: np.ndarray,
    size: tuple[int, int],
    *,
    width_px: float = 2.0,
    smoothing_px: float = 0.8,
    supersample: int = 3,
) -> np.ndarray:
    """Coverage in [0, 1] of the placed region boundaries on a *size* image."""
    s = int(supersample)
    matrix = np.asarray(atlas_to_image, dtype=np.float64)
    if matrix.shape == (2, 3):
        matrix = np.vstack([matrix, [0.0, 0.0, 1.0]])
    px, py = supersampled_positions(size, s)
    inverse = np.linalg.inv(matrix)
    native_x = (inverse[0, 0] * px + inverse[0, 1] * py + inverse[0, 2]).astype(np.float32)
    native_y = (inverse[1, 0] * px + inverse[1, 1] * py + inverse[1, 2]).astype(np.float32)
    owner = smooth_owner_map(labels, native_x, native_y, smoothing_px=smoothing_px)
    edges, _horizontal, _vertical = region_boundaries(owner)
    return stroke_boundaries(edges, size, s, width_px)


COARSE_STEP = 8


def supersampled_positions(
    size: tuple[int, int],
    supersample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Image-pixel ``(x, y)`` of every centre of the *supersample*-times finer
    grid over *size*.
    """
    width, height = size
    s = int(supersample)
    xs = (np.arange(width * s, dtype=np.float32) - (s - 1) / 2) / s
    ys = (np.arange(height * s, dtype=np.float32) - (s - 1) / 2) / s
    map_x, map_y = np.meshgrid(xs, ys)
    return map_x, map_y


def smooth_owner_map(
    labels: np.ndarray,
    native_x: np.ndarray,
    native_y: np.ndarray,
    *,
    smoothing_px: float,
) -> np.ndarray:
    """Region of each fine pixel: the one whose blurred indicator covers it most."""
    height, width = labels.shape
    owner = np.zeros(native_x.shape, dtype=labels.dtype)
    best = np.full(native_x.shape, -1.0, dtype=np.float32)
    pad = int(np.ceil(3 * smoothing_px)) + 2
    coarse_x = native_x[::COARSE_STEP, ::COARSE_STEP]
    coarse_y = native_y[::COARSE_STEP, ::COARSE_STEP]
    for region in np.unique(labels):
        mask = labels == region
        if region == 0:
            box = (0, width, 0, height)
        else:
            ys, xs = np.nonzero(mask)
            box = (
                max(xs.min() - pad, 0),
                min(xs.max() + pad + 1, width),
                max(ys.min() - pad, 0),
                min(ys.max() + pad + 1, height),
            )
        x0, x1, y0, y1 = box
        indicator = mask[y0:y1, x0:x1].astype(np.float32)
        if smoothing_px > 0:
            indicator = cv2.GaussianBlur(
                indicator,
                (0, 0),
                smoothing_px,
                borderType=cv2.BORDER_REPLICATE if region == 0 else cv2.BORDER_CONSTANT,
            )
        near = (coarse_x >= x0 - 1) & (coarse_x <= x1) & (coarse_y >= y0 - 1) & (coarse_y <= y1)
        rows, cols = np.nonzero(near.any(axis=1))[0], np.nonzero(near.any(axis=0))[0]
        if rows.size == 0 or cols.size == 0:
            continue
        r0 = max(int(rows[0]) * COARSE_STEP - COARSE_STEP, 0)
        r1 = min(int(rows[-1]) * COARSE_STEP + 2 * COARSE_STEP, native_x.shape[0])
        c0 = max(int(cols[0]) * COARSE_STEP - COARSE_STEP, 0)
        c1 = min(int(cols[-1]) * COARSE_STEP + 2 * COARSE_STEP, native_x.shape[1])
        cover = cv2.remap(
            indicator,
            np.ascontiguousarray(native_x[r0:r1, c0:c1] - np.float32(x0)),
            np.ascontiguousarray(native_y[r0:r1, c0:c1] - np.float32(y0)),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float(region == 0),
        )
        view_best = best[r0:r1, c0:c1]
        wins = cover > view_best
        view_best[wins] = cover[wins]
        owner[r0:r1, c0:c1][wins] = region
    return owner


def region_boundaries(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where neighbouring pixels of *labels* hold different ids."""
    horizontal = labels[:, 1:] != labels[:, :-1]
    vertical = labels[1:, :] != labels[:-1, :]
    edges = np.zeros(labels.shape, dtype=bool)
    edges[:, 1:] |= horizontal
    edges[1:, :] |= vertical
    return edges, horizontal, vertical


def stroke_boundaries(
    edges: np.ndarray,
    size: tuple[int, int],
    supersample: int,
    width_px: float,
) -> np.ndarray:
    """Coverage in [0, 1] of the fine-grid *edges*, widened to *width_px* and antialiased."""
    radius = max(0.5, width_px * supersample / 2.0)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * int(np.ceil(radius)) + 1,) * 2,
    )
    stroke = cv2.dilate(edges.astype(np.uint8) * 255, kernel)
    coverage = cv2.resize(stroke, size, interpolation=cv2.INTER_AREA)
    return coverage.astype(np.float32) / 255.0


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
    """Polylines of every region at ontology *depth*, in atlas-native pixels."""
    labels = AtlasPlanes.at(atlas, plane, position_mm, pitch_deg, yaw_deg).sample(ANNOTATION)
    contours = region_contours(
        labels_at(labels, atlas, depth), smooth_window=smooth_window, min_area_px=min_area_px
    )
    return [poly for _uid, polys in sorted(contours.items()) for poly in polys]
