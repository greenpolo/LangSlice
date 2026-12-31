"""The stored six numbers as a linear placement, and back."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.geometry.affine import denormalized_affine, normalized_affine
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


def params_after_grid_step(
    start_params: Sequence[float],
    working_size: Sequence[int],
    working_to_image: np.ndarray,
    step: np.ndarray,
) -> list[float]:
    """Store a placement found on a resized render as six numbers.

    A fit on a fixed image grid made at another size than the working frame answers
    with *step*; the numbers are normalized against the working frame through
    the pixel-centre map the render was placed by, so the placement is drawn
    exactly where the fit found it at every size.

    Parameters
    ----------
    start_params
        The six numbers the render was placed by.
    working_size
        The working frame's ``(width, height)``.
    working_to_image
        3x3 on ``[x, y, 1]``, working-frame pixel centres onto the render's.
    step
        3x3 on the render's ``[x, y, 1]``: a render pixel to where it met the
        atlas under the start, so the new placement is the start's ``@ step``.

    Returns the new placement's six normalized numbers.
    """
    size = (int(working_size[0]), int(working_size[1]))
    to_image = np.asarray(working_to_image, dtype=np.float64)
    start = np.vstack([denormalized_affine(list(start_params), size), [0.0, 0.0, 1.0]])
    on_working = np.linalg.inv(to_image) @ np.asarray(step, np.float64)
    return normalized_affine((start @ on_working @ to_image)[:2], size)


def digest(value: object) -> str:
    """SHA-256 of a JSON value (sorted keys; what JSON cannot hold hashed as text)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
