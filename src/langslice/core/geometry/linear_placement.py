"""A stored transform as a linear placement: the anchoring, and the six numbers it replaced."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.geometry.affine import (
    denormalized_affine,
    pixel_fraction_map,
)
from langslice.core.pictures.canvas import CanvasGeometry, canvas_geometry
from langslice.core.space import Plane

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas


def linear_placement_matrix(
    image_size: tuple[int, int],
    um_per_px: float,
    atlas: BrainAtlas,
    position_mm: float,
    plane: Plane,
    pitch_deg: float,
    yaw_deg: float,
    params: Any,
) -> tuple[np.ndarray, CanvasGeometry]:
    """``(plane_to_render, geometry)``: the linear placement on a render.

    *plane_to_render* (3x3) maps native atlas-plane pixel centres ``[x, y, 1]``
    (the plane :class:`langslice.core.atlas.planes.AtlasPlanes` samples at
    *position_mm*, *plane* and the cutting angles) onto pixel centres of the
    oriented section render of *image_size* that the six stored numbers
    *params* are normalized against, at *um_per_px*: the inverse of a
    placement's ``pixels_to_plane`` there. The one geometry path from a stored
    placement to the atlas. ``ValueError`` for a singular or non-finite
    placement.
    """
    matrix = np.vstack([denormalized_affine(params, image_size), [0.0, 0.0, 1.0]])
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The written affine is singular") from exc
    if not np.isfinite(inverse).all():
        raise ValueError("The written affine cannot be inverted to finite coordinates")
    planes = AtlasPlanes.at(atlas, plane, position_mm, pitch_deg, yaw_deg)
    geometry = canvas_geometry(image_size, um_per_px, planes)
    plane_to_render = inverse @ geometry.plane_to_section_frame()
    if not np.isfinite(plane_to_render).all():
        raise ValueError("Atlas placement produced non-finite coordinates")
    return plane_to_render, geometry


def plane_px_per_mm(planes: AtlasPlanes) -> np.ndarray:
    """3x3 from millimetres of *planes*' native grid (pixel ``(0, 0)`` at 0) to its pixels."""
    x_um, y_um = planes.px_um
    return np.diag([1000.0 / x_um, 1000.0 / y_um, 1.0])


def grid_to_plane(
    fraction_to_plane_mm: Sequence[Sequence[float]], size: tuple[int, int], planes: AtlasPlanes
) -> np.ndarray:
    """3x3 from pixel centres of a section grid of *size* to *planes*' native pixels under the
    anchoring *fraction_to_plane_mm*; ``ValueError`` when it is not finite."""
    anchoring = np.vstack([np.asarray(fraction_to_plane_mm, np.float64), [0.0, 0.0, 1.0]])
    matrix = plane_px_per_mm(planes) @ anchoring @ pixel_fraction_map(size)
    if not np.isfinite(matrix).all():
        raise ValueError("The written anchoring is not finite")
    return matrix


def anchoring_of(
    grid_to_plane_px: np.ndarray, size: tuple[int, int], planes: AtlasPlanes
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """The anchoring (2x3, section fractions to plane millimetres) of *grid_to_plane_px*, the
    map from pixel centres of a section grid of *size* to *planes*' native pixels."""
    to_px = np.vstack([np.asarray(grid_to_plane_px, np.float64)[:2], [0.0, 0.0, 1.0]])
    held = np.linalg.inv(plane_px_per_mm(planes)) @ to_px @ np.linalg.inv(pixel_fraction_map(size))
    first, second = ([float(v) for v in row] for row in held[:2])
    return (first[0], first[1], first[2]), (second[0], second[1], second[2])


def digest(value: object) -> str:
    """SHA-256 of a JSON value (sorted keys; what JSON cannot hold hashed as text)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
