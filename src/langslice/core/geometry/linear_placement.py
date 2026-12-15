"""The stored six numbers as a linear placement, and back.

:func:`linear_placement_matrix` places the native atlas plane on the render
the six numbers are normalized against (the one geometry path from a stored
placement to the atlas: the fit grid,
:func:`langslice.core.stack.record_store.fit_grid`, and the job folder's maps
start here); :func:`params_after_grid_step` stores a placement found on a
grid as six numbers again. Nothing here changes the stack.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from langslice.core.geometry.affine import denormalized_affine, normalized_affine
from langslice.core.pictures.canvas import CanvasGeometry, canvas_geometry
from langslice.core.space import Plane


def linear_placement_matrix(
    image_size: tuple[int, int],
    um_per_px: float,
    atlas: Any,
    position_mm: float,
    plane: Plane,
    pitch_deg: float,
    yaw_deg: float,
    params: Any,
) -> tuple[np.ndarray, CanvasGeometry]:
    """``(plane_to_render, geometry)``: the linear placement on a render.

    *plane_to_render* (3x3) maps native atlas-plane pixel centres ``[x, y,
    1]`` (the plane :class:`langslice.core.atlas.planes.AtlasPlanes` samples
    at *position_mm*, *plane* and the cutting angles) onto pixel centres of
    the oriented section render of *image_size* that the six stored numbers
    *params* are normalized against, at *um_per_px* (the render's): the
    inverse of a placement's ``pixels_to_plane`` there
    (:meth:`langslice.core.geometry.placement.Placement.from_plane_to_pixels`). The one
    geometry path from a stored placement to the atlas: the deformable fit
    grid and the job folder's maps and ``registration.json``
    (:mod:`langslice.core.maps.section_maps`) both go through it.
    ``ValueError`` for a singular or non-finite placement.
    """
    matrix = np.vstack([denormalized_affine(params, image_size), [0.0, 0.0, 1.0]])
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The written affine is singular") from exc
    if not np.isfinite(inverse).all():
        raise ValueError("The written affine cannot be inverted to finite coordinates")
    geometry = canvas_geometry(image_size, um_per_px, atlas, position_mm, plane, pitch_deg, yaw_deg)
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

    A fit on a fit grid (:func:`langslice.core.stack.record_store.fit_grid`)
    made at another size than the working frame answers with *step*; the
    numbers are normalized against the working frame, as stored transforms
    are, through the pixel-centre map the render was placed by, so the new
    placement is drawn exactly where the fit found it at every size.

    Parameters
    ----------
    start_params : Sequence[float]
        The six numbers the render was placed by.
    working_size : Sequence[int]
        The working frame's ``(width, height)``, the metadata's
        ``working_size``.
    working_to_image : numpy.ndarray
        3x3 on ``[x, y, 1]``, working-frame pixel centres onto the
        render's, the metadata's ``working_to_image``.
    step : numpy.ndarray
        3x3 on the render's ``[x, y, 1]``: a render pixel to where it met
        the atlas under the start, so the new placement on the render is
        the start's ``@ step``.

    Returns
    -------
    list[float]
        The new placement's six normalized numbers.
    """
    size = (int(working_size[0]), int(working_size[1]))
    to_image = np.asarray(working_to_image, dtype=np.float64)
    start = np.vstack([denormalized_affine(list(start_params), size), [0.0, 0.0, 1.0]])
    on_working = np.linalg.inv(to_image) @ np.asarray(step, np.float64)
    return normalized_affine((start @ on_working @ to_image)[:2], size)


def digest(value: object) -> str:
    """SHA-256 of a JSON value (sorted keys; a value JSON cannot hold is
    hashed as its text): the fingerprints' and call keys' hash."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
