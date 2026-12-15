"""A record's fields from the step that made them: onto the section, composed."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from scipy import ndimage

from langslice.core.geometry.grids import WorkingGrid
from langslice.core.geometry.triangulation import PiecewiseAffine

_map_coordinates = cast("Callable[..., np.ndarray]", ndimage.map_coordinates)


@dataclass(frozen=True)
class EngineStep:
    """An engine's step as it produced it, on its working grid.

    Parameters
    ----------
    grid
        The working grid the engine fitted on, over the section grid.
    field_mm
        Section to placed atlas, ``(rows, cols, 2)`` float32 ``(dx, dy)`` in
        millimetres on ``grid``.
    inverse_field_mm
        Placed atlas to section, the same shape, units and grid.
    """

    grid: WorkingGrid
    field_mm: np.ndarray
    inverse_field_mm: np.ndarray


@dataclass(frozen=True)
class MeshStep:
    """A landmark application's step: its triangle mesh, in section pixels.

    Parameters
    ----------
    source_xy
        The mesh's vertices on the section, ``(n, 2)`` pixel ``(x, y)``, the
        four fixed corners first.
    target_xy
        Where each vertex goes on the placed atlas, the same shape.
    simplices
        The mesh's triangles, ``(m, 3)`` vertex indices, as its Delaunay
        triangulation made them.
    """

    source_xy: np.ndarray
    target_xy: np.ndarray
    simplices: np.ndarray


StoredStep = EngineStep | MeshStep


def carry_to_section(step: EngineStep) -> tuple[np.ndarray, np.ndarray]:
    """Carry an engine's step onto the section grid, bilinearly.

    Returns the step's forward and inverse fields on the section grid,
    ``(height, width, 2)`` float32.
    """
    field_mm = step.grid.field_to_section(step.field_mm)
    inverse_mm = step.grid.field_to_section(step.inverse_field_mm)
    return field_mm, inverse_mm


def mesh_fields(
    step: MeshStep, section_size: tuple[int, int], mm_per_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a landmark mesh's fields at every section pixel centre.

    Returns the forward field (section to placed atlas) and the inverse (placed
    atlas to section), ``(height, width, 2)`` float64 ``(dx, dy)`` in
    millimetres; the forward is NaN outside the mesh.
    """
    mesh = PiecewiseAffine(step.source_xy, step.target_xy)
    if not np.array_equal(mesh.simplices, step.simplices):
        mesh = PiecewiseAffine(step.source_xy, step.target_xy, step.simplices)
    xx, yy = _pixel_centres(section_size)
    points = np.stack([xx, yy], -1)
    forward = mesh.map(points)
    inverse = mesh.inverse(points)
    return (forward - points) * mm_per_px, (inverse - points) * mm_per_px


def sample_field(field_mm: np.ndarray, coordinates_px: np.ndarray) -> np.ndarray:
    """Sample a ``(rows, cols, 2)`` field bilinearly at pixel ``(x, y)`` positions
    ``(..., 2)`` of its own grid (the nearest edge value beyond the edge),
    float32.
    """
    rows, cols = coordinates_px[..., 1], coordinates_px[..., 0]
    channels = [
        _map_coordinates(field_mm[..., k], [rows, cols], order=1, mode="nearest") for k in range(2)
    ]
    return np.stack(channels, axis=-1).astype(np.float32)


def remap_field(
    field_mm: np.ndarray, map_x: np.ndarray, map_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a field's two components as the section pictures do.

    Samples a ``(rows, cols, 2)`` field at pixel ``map_x``, ``map_y`` (float32
    arrays of one shape; the nearest edge value beyond the edge) and returns
    its ``x`` and ``y`` components there, float32. It is :func:`cv2.remap`,
    bilinear: the arithmetic the pictures use, which :func:`sample_field` does
    not share.
    """
    dx, dy = (
        cv2.remap(
            np.ascontiguousarray(field_mm[..., axis], dtype=np.float32),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        for axis in range(2)
    )
    return dx, dy


def compose_forward(step_mm: np.ndarray, previous_mm: np.ndarray, mm_per_px: float) -> np.ndarray:
    """Compose a step's forward field onto the record it was fitted on.

    Section point p goes to p + w(p) in the previous frame, then on by the
    previous field there. Both fields are on the section grid; the result is
    ``(height, width, 2)``.
    """
    height, width, _ = cast("tuple[int, int, int]", step_mm.shape)
    xx, yy = _pixel_centres((width, height))
    moved_x = xx + step_mm[..., 0] / mm_per_px
    moved_y = yy + step_mm[..., 1] / mm_per_px
    moved = np.stack([moved_x, moved_y], axis=-1)
    return step_mm + sample_field(previous_mm, moved)


def compose_inverse(
    step_inverse_mm: np.ndarray,
    previous_inverse_mm: np.ndarray,
    mm_per_px: float,
) -> np.ndarray:
    """Compose a step's inverse field after the previous record's inverse.

    Placed point q goes to q + v_prev(q), then on by the step's inverse there.
    Both fields are on the section grid; the result is ``(height, width, 2)``.
    """
    height, width, _ = cast("tuple[int, int, int]", step_inverse_mm.shape)
    xx, yy = _pixel_centres((width, height))
    back_x = xx + previous_inverse_mm[..., 0] / mm_per_px
    back_y = yy + previous_inverse_mm[..., 1] / mm_per_px
    back = np.stack([back_x, back_y], axis=-1)
    return previous_inverse_mm + sample_field(step_inverse_mm, back)


def rebuilt_fields(
    step: StoredStep,
    section_size: tuple[int, int],
    mm_per_px: float,
    previous: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild a saved record's fields from its step, as its fit made them.

    *previous* is the forward and inverse fields of the record the step was
    fitted on, as stored; None for a step on the linear placement. Returns the
    forward and inverse fields on the section grid, before rounding to storage
    precision.
    """
    if isinstance(step, MeshStep):
        forward_mm, inverse_mm = mesh_fields(step, section_size, mm_per_px)
        step_mm = forward_mm.astype(np.float32)
        step_inverse_mm = inverse_mm.astype(np.float32)
    else:
        step_mm, step_inverse_mm = carry_to_section(step)
    if previous is None:
        return step_mm, step_inverse_mm
    field_mm = compose_forward(step_mm, previous[0], mm_per_px)
    inverse_mm = compose_inverse(step_inverse_mm, previous[1], mm_per_px)
    return field_mm, inverse_mm


def _pixel_centres(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``x`` and ``y`` of every pixel centre of a grid, float64."""
    width, height = size
    pixels = np.indices((height, width), dtype=np.float64)
    return pixels[1, ...], pixels[0, ...]
