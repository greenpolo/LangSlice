"""Where a section sits in the atlas: one plane and one affine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.space import PLANES, Plane

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas


def millimetres(spacing_mm: float) -> np.ndarray:
    """3x3: a pixel ``[x, y, 1]`` of a grid at *spacing_mm* to millimetres."""
    return np.diag([float(spacing_mm), float(spacing_mm), 1.0])


@dataclass(frozen=True, eq=False)
class Placement:
    """A section's linear placement: ``slicing_plane`` names the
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
        cls, slicing_plane: Plane, plane: SlicePlane, pixels_to_plane: Any, spacing_mm: float
    ) -> Placement:
        """The placement whose map from the pixels of a grid at *spacing_mm*
        to the native plane is *pixels_to_plane* (3x3, or 2x3)."""
        if not (np.isfinite(spacing_mm) and spacing_mm > 0):
            raise ValueError("spacing_mm must be positive and finite")
        matrix = np.asarray(pixels_to_plane, dtype=np.float64)
        if matrix.shape == (2, 3):
            matrix = np.vstack([matrix, [0.0, 0.0, 1.0]])
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-12)
        ):
            raise ValueError("pixels_to_plane must be a finite 3x3 affine")
        on_mm = matrix @ np.linalg.inv(millimetres(spacing_mm))
        on_mm[2] = (0.0, 0.0, 1.0)
        return cls(slicing_plane, plane, AffineTransform(on_mm))

    @classmethod
    def from_plane_to_pixels(
        cls, slicing_plane: Plane, plane: SlicePlane, plane_to_pixels: Any, spacing_mm: float
    ) -> Placement:
        """The placement whose map from the native plane to the pixels of a
        grid at *spacing_mm* is *plane_to_pixels* (3x3)."""
        if not (np.isfinite(spacing_mm) and spacing_mm > 0):
            raise ValueError("spacing_mm must be positive and finite")
        matrix = np.asarray(plane_to_pixels, dtype=np.float64)
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix[:2, :2])) < 1e-12
        ):
            raise ValueError("plane_to_pixels must be a finite invertible 3x3 affine")
        to_px = 1.0 / float(spacing_mm)
        on_mm = np.linalg.inv(matrix) @ np.diag([to_px, to_px, 1.0])
        on_mm[2] = (0.0, 0.0, 1.0)
        return cls(slicing_plane, plane, AffineTransform(on_mm))

    def pixels_to_plane(self, spacing_mm: float) -> np.ndarray:
        """3x3: pixel centres of a grid at *spacing_mm* (pixel ``i`` at ``i *
        spacing_mm``) to native plane pixel centres."""
        return self.section_to_plane.matrix @ millimetres(spacing_mm)

    def plane_to_pixels(self, spacing_mm: float) -> np.ndarray:
        """3x3: the inverse of :meth:`pixels_to_plane`."""
        to_px = 1.0 / float(spacing_mm)
        return np.diag([to_px, to_px, 1.0]) @ np.linalg.inv(self.section_to_plane.matrix)

    def on(self, atlas: BrainAtlas) -> AtlasPlanes:
        """The plane of *atlas* the placement puts the section on."""
        return self.plane.on(atlas, self.slicing_plane)

    def same(self, other: Placement) -> bool:
        """Whether *other* is this placement to round-off (1e-9 of a millimetre, a degree or
        a pixel): a placement read back from storage or recomputed differs in the last bits."""
        return (
            self.slicing_plane == other.slicing_plane
            and np.allclose(
                (self.plane.position_mm, *self.plane.angles),
                (other.plane.position_mm, *other.plane.angles),
                rtol=1e-9,
                atol=1e-9,
            )
            and np.allclose(
                self.section_to_plane.matrix, other.section_to_plane.matrix, rtol=1e-9, atol=1e-9
            )
        )
