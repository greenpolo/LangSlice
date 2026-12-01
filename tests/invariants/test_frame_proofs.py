"""Invariants of the pixel frames, proved in symbols through the code itself.

``pixel_center_map`` and ``pixel_fraction_map`` are run on symbols, so each
identity below holds for every image size, not for the sizes a test happened
to draw. Proof level: symbolic, machine-checked (sympy simplifies the
difference to zero).

The last test is a counterexample, not a proof: the plane a position names
is not continuous in the cutting angles. It is marked as an expected failure
so that it reports the day the code changes.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy

from langslice.core.geometry.affine import pixel_center_map, pixel_fraction_map
from langslice.core.geometry.oblique import plane_index_affine
from tests.deformable_synthetic import SyntheticAtlas

FIRST = sympy.symbols("w h", positive=True)
SECOND = sympy.symbols("W H", positive=True)
THIRD = sympy.symbols("U V", positive=True)
SHIFT = sympy.symbols("p q", real=True)


def exact(matrix: np.ndarray) -> sympy.Matrix:
    return sympy.Matrix(matrix.tolist())


def is_zero(matrix: sympy.Matrix) -> bool:
    return all(sympy.simplify(entry) == 0 for entry in matrix)


def test_carrying_a_frame_through_a_middle_grid_is_the_direct_map() -> None:
    """Invariant: centre maps compose, for all sizes. Proof level: symbolic."""
    through = exact(pixel_center_map(SECOND, THIRD)) * exact(pixel_center_map(FIRST, SECOND))
    assert is_zero(through - exact(pixel_center_map(FIRST, THIRD)))


def test_the_way_back_is_the_inverse() -> None:
    """Invariant: the map back undoes the map there, for all sizes and any
    placement offset. Proof level: symbolic."""
    there = exact(pixel_center_map(FIRST, SECOND, SHIFT))
    back = exact(pixel_center_map(SECOND, FIRST)) * sympy.Matrix(
        [[1, 0, -SHIFT[0]], [0, 1, -SHIFT[1]], [0, 0, 1]]
    )
    assert is_zero(back * there - sympy.eye(3))


def test_the_centre_and_fraction_conventions_agree() -> None:
    """Invariant: a pixel keeps its fraction of the frame when the frame is
    resized, so pixels counted from centres and positions counted as
    fractions name one place (the law the fit-grid offset broke). Proof
    level: symbolic."""
    resized = exact(pixel_fraction_map(SECOND)) * exact(pixel_center_map(FIRST, SECOND))
    assert is_zero(resized - exact(pixel_fraction_map(FIRST)))


def test_the_frames_middle_is_one_half_at_every_size() -> None:
    """Invariant: the middle of the pixel grid is the fraction one half on
    both axes. Proof level: symbolic."""
    middle = sympy.Matrix([(FIRST[0] - 1) / 2, (FIRST[1] - 1) / 2, 1])
    at = exact(pixel_fraction_map(FIRST)) * middle
    assert is_zero(at - sympy.Matrix([sympy.Rational(1, 2), sympy.Rational(1, 2), 1]))


@pytest.mark.xfail(
    strict=True,
    reason="a flat plane is snapped to the nearest voxel plane and a tilted one is not",
)
def test_the_plane_of_a_position_is_continuous_in_the_cutting_angles() -> None:
    """Counterexample: on the 50 um synthetic atlas the position 0.124 mm
    names the voxel plane at 0.100 mm while the angles are exactly zero and
    the plane at 0.124 mm at any other angle, however small. A section's
    stored position and its atlas coordinates differ by up to half a voxel
    on a flat stack, and by nothing once the stack has a tilt."""
    atlas = SyntheticAtlas()
    flat = plane_index_affine(atlas, 0.124, "coronal", 0.0, 0.0)
    barely_tilted = plane_index_affine(atlas, 0.124, "coronal", 1e-9, 0.0)
    assert np.allclose(flat, barely_tilted, atol=1e-3)
