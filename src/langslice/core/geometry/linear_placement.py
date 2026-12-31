"""A stored transform's anchoring: the 2x3 from section fractions to plane millimetres."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import numpy.typing as npt

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.geometry.affine import pixel_fraction_map

Row = tuple[float, float, float]
Anchoring = tuple[Row, Row]
"""Fractions of the oriented section (0 to 1 edge to edge) to millimetres of the native atlas
plane (its pixel ``(0, 0)`` at 0), QuickNII's anchoring on the stack's plane."""


def plane_px_per_mm(planes: AtlasPlanes) -> np.ndarray:
    """3x3 from millimetres of *planes*' native grid to its pixels."""
    x_um, y_um = planes.px_um
    return np.diag([1000.0 / x_um, 1000.0 / y_um, 1.0])


def grid_to_plane(
    anchoring: npt.ArrayLike, size: tuple[int, int], planes: AtlasPlanes
) -> np.ndarray:
    """3x3 from pixel centres of a section grid of *size* to *planes*' native pixels under
    *anchoring*; ``ValueError`` when it is not finite."""
    held = np.vstack([np.asarray(anchoring, np.float64), [0.0, 0.0, 1.0]])
    matrix = plane_px_per_mm(planes) @ held @ pixel_fraction_map(size)
    if not np.isfinite(matrix).all():
        raise ValueError("The written anchoring is not finite")
    return matrix


def anchoring_of(
    grid_to_plane_px: npt.ArrayLike, size: tuple[int, int], planes: AtlasPlanes
) -> Anchoring:
    """The anchoring of *grid_to_plane_px*, pixel centres of a section grid of *size* to
    *planes*' native pixels."""
    to_px = np.vstack([np.asarray(grid_to_plane_px, np.float64)[:2], [0.0, 0.0, 1.0]])
    held = np.linalg.inv(plane_px_per_mm(planes)) @ to_px @ np.linalg.inv(pixel_fraction_map(size))
    (a, b, c), (d, e, f) = (tuple(float(v) for v in row) for row in held[:2])
    return (a, b, c), (d, e, f)


def digest(value: object) -> str:
    """SHA-256 of a JSON value (sorted keys; what JSON cannot hold hashed as text)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
