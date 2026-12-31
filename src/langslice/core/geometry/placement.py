"""Where a section sits in the atlas: one plane and one affine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.space import PLANES, Plane

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas


def millimetres(spacing_mm: float) -> np.ndarray:
    """3x3: a pixel ``[x, y, 1]`` of a grid at *spacing_mm* to millimetres."""
    return np.diag([float(spacing_mm), float(spacing_mm), 1.0])


def checked_affine(matrix: npt.ArrayLike, what: str) -> np.ndarray:
    """*matrix* (2x3, or 3x3 with last row ``[0, 0, 1]``) as a 3x3; ``ValueError`` unless
    finite and invertible."""
    held = np.asarray(matrix, dtype=np.float64)
    if held.shape == (2, 3):
        held = np.vstack([held, [0.0, 0.0, 1.0]])
    if (
        held.shape != (3, 3)
        or not np.isfinite(held).all()
        or not np.allclose(held[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-12)
        or abs(np.linalg.det(held[:2, :2])) < 1e-12
    ):
        raise ValueError(f"{what} must be a finite invertible 3x3 affine")
    return held


@dataclass(frozen=True, eq=False)
class Placement:
    """A section's linear placement: the job's ``slicing_plane``, the ``plane`` it cuts the
    atlas at and ``section_to_plane`` (3x3) from the section's millimetres to native plane
    pixel centres. ``ValueError`` for a matrix that is not a finite invertible affine."""

    slicing_plane: Plane
    plane: SlicePlane
    section_to_plane: AffineTransform

    def __post_init__(self) -> None:
        checked_affine(self.section_to_plane.matrix, "section_to_plane")
        if self.slicing_plane not in PLANES:
            raise ValueError(f"Unknown plane: {self.slicing_plane!r}")

    @classmethod
    def on_pixels(
        cls,
        slicing_plane: Plane,
        plane: SlicePlane,
        pixels_to_plane: npt.ArrayLike,
        spacing_mm: float,
    ) -> Placement:
        """The placement mapping the pixels of a grid at *spacing_mm* to the plane by
        *pixels_to_plane* (3x3 or 2x3)."""
        on_mm = checked_affine(pixels_to_plane, "pixels_to_plane") @ np.linalg.inv(
            millimetres(_spacing(spacing_mm))
        )
        on_mm[2] = (0.0, 0.0, 1.0)
        return cls(slicing_plane, plane, AffineTransform(on_mm))

    @classmethod
    def from_plane_to_pixels(
        cls,
        slicing_plane: Plane,
        plane: SlicePlane,
        plane_to_pixels: npt.ArrayLike,
        spacing_mm: float,
    ) -> Placement:
        """The placement whose map from the plane to the pixels of a grid at *spacing_mm* is
        *plane_to_pixels* (3x3)."""
        to_px = 1.0 / _spacing(spacing_mm)
        held = checked_affine(plane_to_pixels, "plane_to_pixels")
        on_mm = np.linalg.inv(held) @ np.diag([to_px, to_px, 1.0])
        on_mm[2] = (0.0, 0.0, 1.0)
        return cls(slicing_plane, plane, AffineTransform(on_mm))

    def pixels_to_plane(self, spacing_mm: float) -> np.ndarray:
        """3x3: pixel centres of a grid at *spacing_mm* to native plane pixel centres."""
        return self.section_to_plane.matrix @ millimetres(spacing_mm)

    def plane_to_pixels(self, spacing_mm: float) -> np.ndarray:
        """3x3: the inverse of :meth:`pixels_to_plane`."""
        to_px = 1.0 / float(spacing_mm)
        return np.diag([to_px, to_px, 1.0]) @ np.linalg.inv(self.section_to_plane.matrix)

    def on(self, atlas: BrainAtlas) -> AtlasPlanes:
        """The plane of *atlas* the placement puts the section on."""
        return self.plane.on(atlas, self.slicing_plane)

    def same(self, other: Placement) -> bool:
        """Whether *other* is this placement to round-off (1e-9)."""
        mine = (self.plane.position_mm, *self.plane.angles)
        theirs = (other.plane.position_mm, *other.plane.angles)
        return (
            self.slicing_plane == other.slicing_plane
            and np.allclose(mine, theirs, rtol=1e-9, atol=1e-9)
            and np.allclose(
                self.section_to_plane.matrix, other.section_to_plane.matrix, rtol=1e-9, atol=1e-9
            )
        )


def _spacing(spacing_mm: float) -> float:
    if not (np.isfinite(spacing_mm) and spacing_mm > 0):
        raise ValueError("spacing_mm must be positive and finite")
    return float(spacing_mm)
