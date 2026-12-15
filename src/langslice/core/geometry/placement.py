"""Where a section sits in the atlas: one plane and one affine.

A section's linear placement is a :class:`~langslice.core.atlas.planes.SlicePlane`
(its position along the slicing axis and its cutting angles) and one
:class:`~langslice.core.geometry.transforms.AffineTransform`,
``section_to_plane``, from the section's millimetres to pixel centres of the
native atlas plane that SlicePlane cuts (ITK's direction: the fixed section to
the moving atlas). Every holder of a placement holds this; every matrix on a
grid of pixels is made from it at that grid.

Pixel convention (ITK's): a pixel's centre is its integer index. A section's
fit grid puts pixel ``i``'s centre at ``i * mm_per_px`` millimetres, so pixel
``(0, 0)``'s centre is at ``(0, 0)`` mm. Fractions of an image (the stored
six numbers, QuickNII's anchoring) run edge to edge from 0 to 1 and are
converted at that one boundary
(:func:`langslice.core.geometry.affine.pixel_fraction_map`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.space import PLANES, Plane


def millimetres(mm_per_px: float) -> np.ndarray:
    """3x3: a pixel ``[x, y, 1]`` of a grid at *mm_per_px* to millimetres."""
    return np.diag([float(mm_per_px), float(mm_per_px), 1.0])


@dataclass(frozen=True, eq=False)
class Placement:
    """A section's linear placement (module text): ``slicing_plane`` names the
    job's slicing axis (``coronal``, ``sagittal`` or ``horizontal``), ``plane``
    where it cuts the atlas, ``section_to_plane`` (3x3) the section's
    millimetres to native plane pixel centres. ``ValueError`` for a matrix
    that is not a finite invertible 2-D affine."""

    slicing_plane: Plane
    plane: SlicePlane
    section_to_plane: AffineTransform

    def __post_init__(self) -> None:
        matrix = self.section_to_plane.matrix
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix[:2, :2])) < 1e-12
        ):
            raise ValueError("section_to_plane must be a finite invertible 3x3 affine")
        if self.slicing_plane not in PLANES:
            raise ValueError(f"Unknown plane: {self.slicing_plane!r}")

    @classmethod
    def on_pixels(
        cls, slicing_plane: Plane, plane: SlicePlane, pixels_to_plane: Any, mm_per_px: float
    ) -> Placement:
        """The placement whose map from the pixels of a grid at *mm_per_px*
        to the native plane is *pixels_to_plane* (3x3, or 2x3)."""
        if not (np.isfinite(mm_per_px) and mm_per_px > 0):
            raise ValueError("mm_per_px must be positive and finite")
        matrix = np.asarray(pixels_to_plane, dtype=np.float64)
        if matrix.shape == (2, 3):
            matrix = np.vstack([matrix, [0.0, 0.0, 1.0]])
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-12)
        ):
            raise ValueError("pixels_to_plane must be a finite 3x3 affine")
        on_mm = matrix @ np.linalg.inv(millimetres(mm_per_px))
        on_mm[2] = (0.0, 0.0, 1.0)
        return cls(slicing_plane, plane, AffineTransform(on_mm))

    @classmethod
    def from_plane_to_pixels(
        cls, slicing_plane: Plane, plane: SlicePlane, plane_to_pixels: Any, mm_per_px: float
    ) -> Placement:
        """The placement whose map from the native plane to the pixels of a
        grid at *mm_per_px* is *plane_to_pixels* (3x3)."""
        if not (np.isfinite(mm_per_px) and mm_per_px > 0):
            raise ValueError("mm_per_px must be positive and finite")
        matrix = np.asarray(plane_to_pixels, dtype=np.float64)
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix[:2, :2])) < 1e-12
        ):
            raise ValueError("plane_to_pixels must be a finite invertible 3x3 affine")
        to_px = 1.0 / float(mm_per_px)
        on_mm = np.linalg.inv(matrix) @ np.diag([to_px, to_px, 1.0])
        on_mm[2] = (0.0, 0.0, 1.0)
        return cls(slicing_plane, plane, AffineTransform(on_mm))

    def pixels_to_plane(self, mm_per_px: float) -> np.ndarray:
        """3x3: pixel centres of a grid at *mm_per_px* (pixel ``i`` at ``i *
        mm_per_px``) to native plane pixel centres."""
        return self.section_to_plane.matrix @ millimetres(mm_per_px)

    def plane_to_pixels(self, mm_per_px: float) -> np.ndarray:
        """3x3: the inverse of :meth:`pixels_to_plane`."""
        to_px = 1.0 / float(mm_per_px)
        return np.diag([to_px, to_px, 1.0]) @ np.linalg.inv(self.section_to_plane.matrix)

    def on(self, atlas: Any) -> AtlasPlanes:
        """The plane of *atlas* the placement puts the section on."""
        return self.plane.on(atlas, self.slicing_plane)

    def same(self, other: Placement) -> bool:
        """Whether *other* is this placement exactly."""
        return (
            self.slicing_plane == other.slicing_plane
            and self.plane == other.plane
            and np.array_equal(self.section_to_plane.matrix, other.section_to_plane.matrix)
        )
