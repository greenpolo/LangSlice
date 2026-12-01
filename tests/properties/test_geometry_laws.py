"""The laws the coordinate fixes restored, for every input and not one.

Each test names the fix whose bug it would have caught. The bugs were of one
family: two pieces of code converting between the same two frames by
different arithmetic (pixel centres against pixel edges, fractions against
pixels, one render size against another).
"""

from __future__ import annotations

import json
import math

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st

from langslice.core.fits.deformable.fields import compose_forward, compose_inverse
from langslice.core.geometry.affine import (
    affine_matrix,
    decompose_affine,
    denormalized_affine,
    normalized_affine,
    normalized_physical_affine,
    pixel_center_map,
    pixel_fraction_map,
)
from langslice.core.geometry.oblique import (
    build_rotation_matrix,
    plane_index_affine,
    plane_index_coordinates,
)
from langslice.core.geometry.thin_plate import ThinPlateKernel
from langslice.core.geometry.triangulation import PiecewiseAffine
from langslice.core.jsonable import to_jsonable
from langslice.core.space import PLANES
from tests.deformable_synthetic import SyntheticAtlas

ATLAS = SyntheticAtlas()
SLIVER_AREA = 1e-3
edges = st.integers(min_value=8, max_value=4096)
sizes = st.tuples(edges, edges)
entries = st.floats(min_value=-4.0, max_value=4.0, allow_nan=False)
angles = st.floats(min_value=-179.0, max_value=179.0, allow_nan=False)
scales = st.floats(min_value=0.2, max_value=5.0, allow_nan=False)
shears = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)
shifts = st.floats(min_value=-0.5, max_value=0.5, allow_nan=False)
tilts = st.floats(min_value=-20.0, max_value=20.0, allow_nan=False)


@given(st.lists(entries, min_size=6, max_size=6), sizes)
def test_the_six_stored_numbers_and_the_pixel_matrix_are_inverses(
    numbers: list[float], size: tuple[int, int]
) -> None:
    """fec77a33: a stored transform means one map at every render size."""
    again = normalized_affine(denormalized_affine(numbers, size), size)
    assert np.allclose(again, numbers, rtol=1e-9, atol=1e-9)


@given(angles, scales, scales, shears, shifts, shifts, sizes, st.booleans())
def test_the_knobs_read_back_from_the_matrix_they_built(
    rotation: float,
    scale_x: float,
    scale_y: float,
    shear: float,
    shift_x: float,
    shift_y: float,
    size: tuple[int, int],
    mirrored: bool,
) -> None:
    """ee62c43a and the mirror fixes: a reflection reads back as one, and
    never as a rotation."""
    signed_y = -scale_y if mirrored else scale_y
    matrix = affine_matrix(
        rotation_deg=rotation,
        scale_x=scale_x,
        scale_y=signed_y,
        translate_x=shift_x,
        translate_y=shift_y,
        size=size,
        shear=shear,
    )
    read = decompose_affine(matrix)
    assert read["mirrored"] is mirrored
    assert math.isclose(read["scale_x"], scale_x, abs_tol=1e-3)
    assert math.isclose(read["scale_y"], signed_y, abs_tol=1e-3)
    assert math.isclose(read["shear"], shear, abs_tol=1e-3)
    turned = (read["rotation_deg"] - rotation + 180.0) % 360.0 - 180.0
    assert abs(turned) < 2e-3


@given(
    angles,
    scales,
    scales,
    shears,
    st.floats(min_value=-3.0, max_value=3.0),
    st.floats(min_value=-3.0, max_value=3.0),
    st.tuples(st.integers(16, 600), st.integers(16, 600)),
    st.floats(min_value=1.0, max_value=80.0),
    st.integers(min_value=2, max_value=6),
)
def test_millimetre_knobs_mean_one_map_at_every_resolution(
    rotation: float,
    scale_x: float,
    scale_y: float,
    shear: float,
    shift_x_mm: float,
    shift_y_mm: float,
    size: tuple[int, int],
    um_per_px: float,
    finer: int,
) -> None:
    """fec77a33: the same millimetres at a finer render are the same six numbers."""
    knobs = {
        "rotation_deg": rotation,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "translate_x_mm": shift_x_mm,
        "translate_y_mm": shift_y_mm,
        "shear": shear,
    }
    coarse = normalized_physical_affine(**knobs, size=size, um_per_px=um_per_px)
    fine = normalized_physical_affine(
        **knobs, size=(size[0] * finer, size[1] * finer), um_per_px=um_per_px / finer
    )
    assert np.allclose(coarse, fine, rtol=1e-9, atol=1e-9)


@given(sizes, sizes, sizes)
def test_pixel_centre_maps_compose_and_invert(
    first: tuple[int, int], second: tuple[int, int], third: tuple[int, int]
) -> None:
    """fec77a33: carrying a placement through a middle grid lands where the
    direct map lands, and the way back is the inverse."""
    middle = np.array([(first[0] - 1) / 2.0, (first[1] - 1) / 2.0, 1.0])
    landed = pixel_center_map(first, second) @ middle
    assert np.allclose(landed[:2], [(second[0] - 1) / 2.0, (second[1] - 1) / 2.0])
    through = pixel_center_map(second, third) @ pixel_center_map(first, second)
    assert np.allclose(through, pixel_center_map(first, third), rtol=1e-9, atol=1e-9)
    there_and_back = pixel_center_map(second, first) @ pixel_center_map(first, second)
    assert np.allclose(there_and_back, np.eye(3), rtol=1e-9, atol=1e-9)


@given(sizes)
def test_pixel_centres_sit_half_a_pixel_inside_the_frame(size: tuple[int, int]) -> None:
    """7342a49d: centres and edges are half a pixel apart, alike on both sides."""
    to_fraction = pixel_fraction_map(size)
    first = to_fraction @ np.array([0.0, 0.0, 1.0])
    last = to_fraction @ np.array([size[0] - 1.0, size[1] - 1.0, 1.0])
    assert np.allclose(first[:2], [0.5 / size[0], 0.5 / size[1]])
    assert np.allclose(first[:2] + last[:2], [1.0, 1.0])


@given(tilts, tilts, st.permutations([0, 1, 2]))
def test_cutting_angles_build_a_rotation(pitch: float, yaw: float, axes: list[int]) -> None:
    """007acb82: the plane's turn is a rotation whatever the angles and axes."""
    row_axis, col_axis = axes[0], axes[1]
    turn = build_rotation_matrix(pitch, yaw, row_axis=row_axis, col_axis=col_axis)
    assert np.allclose(turn @ turn.T, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(turn)), 1.0, abs_tol=1e-12)
    pitch_only = build_rotation_matrix(pitch, 0.0, row_axis=row_axis, col_axis=col_axis)
    yaw_only = build_rotation_matrix(0.0, yaw, row_axis=row_axis, col_axis=col_axis)
    assert np.allclose(turn, yaw_only @ pitch_only, atol=1e-12)


@given(
    st.sampled_from(PLANES),
    st.floats(min_value=0.0, max_value=1.0),
    tilts,
    tilts,
)
def test_the_plane_matrix_names_the_voxels_the_plane_grid_samples(
    plane: str, along: float, pitch: float, yaw: float
) -> None:
    """8578a3e2 and fec77a33: the short form of a plane (a matrix) and the
    long form (every pixel's voxel) are one plane."""
    from langslice.core.atlas.load import get_position_range_mm
    from langslice.core.space import as_plane

    cut = as_plane(plane)
    low, high = get_position_range_mm(ATLAS, plane=cut)
    position = low + along * (high - low)
    grid = plane_index_coordinates(ATLAS, position, cut, pitch, yaw)
    matrix = plane_index_affine(ATLAS, position, cut, pitch, yaw)
    rows, cols = np.indices(grid.shape[1:], dtype=float)
    pixels = np.stack([rows, cols, np.ones_like(rows)], axis=0)
    named = np.einsum("ij,jhw->ihw", matrix, pixels)
    assert np.allclose(named, grid, atol=1e-6)


points = st.tuples(
    st.floats(min_value=-10.0, max_value=10.0), st.floats(min_value=-10.0, max_value=10.0)
)


@given(st.lists(points, min_size=5, max_size=12, unique=True), st.data())
def test_a_thin_plate_spline_passes_through_its_landmarks(
    source: list[tuple[float, float]], data: st.DataObject
) -> None:
    """783ea702: a landmark warp puts every landmark on its target."""
    moves = data.draw(st.lists(points, min_size=len(source), max_size=len(source)))
    start = np.asarray(source)
    target = start + 0.02 * np.asarray(moves)
    try:
        spline = ThinPlateKernel(start, target, max_points=64)
    except ValueError:
        assume(False)
        return
    assert np.allclose(spline.forward(start), target, atol=1e-5)
    still = ThinPlateKernel(start, start, max_points=64)
    probes = 0.5 * (start + np.roll(start, 1, axis=0))
    assert np.allclose(still.forward(probes), probes, atol=1e-6)


@given(st.lists(points, min_size=4, max_size=10, unique=True), st.data())
def test_a_triangulation_and_its_inverse_undo_each_other(
    source: list[tuple[float, float]], data: st.DataObject
) -> None:
    """783ea702: every landmark lands on its target and the inverse uses the
    same triangles as the forward map. It found section points a hair apart
    of which the triangulation silently left one out; those are now refused."""
    from scipy.spatial import QhullError

    from langslice.core.geometry.triangulation import DegenerateMesh

    start = np.asarray(source)
    spread = float(np.ptp(start, axis=0).min())
    assume(spread > 1.0)
    moves = data.draw(st.lists(points, min_size=len(source), max_size=len(source)))
    target = start + 0.002 * spread * np.asarray(moves)
    try:
        mesh = PiecewiseAffine(start, target)
    except (DegenerateMesh, QhullError):
        assume(False)
        return
    assume(not mesh.folded.any())
    assert np.allclose(mesh.map(start), target, atol=1e-6)
    corners = start[mesh.simplices]
    edges_a, edges_b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    areas = np.abs(edges_a[:, 0] * edges_b[:, 1] - edges_a[:, 1] * edges_b[:, 0])
    assume(float(areas.min()) > SLIVER_AREA)
    centres = corners.mean(axis=1)
    assert np.allclose(mesh.inverse(mesh.map(centres)), centres, atol=1e-6)


@given(
    st.integers(min_value=4, max_value=24),
    st.integers(min_value=4, max_value=24),
    st.floats(min_value=0.005, max_value=0.1),
    st.integers(min_value=0, max_value=2**31 - 1),
)
def test_a_field_composed_with_no_field_is_itself(
    height: int, width: int, mm_per_px: float, seed: int
) -> None:
    """fec77a33: an identity deformation moves no point, on either side."""
    field = np.random.default_rng(seed).normal(0.0, 0.05, (height, width, 2)).astype(np.float32)
    none = np.zeros_like(field)
    assert np.allclose(compose_forward(field, none, mm_per_px), field, atol=1e-6)
    assert np.allclose(compose_forward(none, field, mm_per_px), field, atol=1e-6)
    assert np.allclose(compose_inverse(field, none, mm_per_px), field, atol=1e-6)
    assert np.allclose(compose_inverse(none, field, mm_per_px), field, atol=1e-6)


@given(
    st.integers(min_value=4, max_value=24),
    st.integers(min_value=4, max_value=24),
    st.floats(min_value=0.005, max_value=0.1),
    points,
    points,
)
def test_two_shifts_compose_to_their_sum(
    height: int,
    width: int,
    mm_per_px: float,
    first: tuple[float, float],
    second: tuple[float, float],
) -> None:
    """07ae19ec: chained warps keep their chain."""
    one = np.broadcast_to(np.float32(first), (height, width, 2)).copy()
    two = np.broadcast_to(np.float32(second), (height, width, 2)).copy()
    assert np.allclose(compose_forward(one, two, mm_per_px), one + two, atol=1e-5)
    assert np.allclose(compose_inverse(one, two, mm_per_px), one + two, atol=1e-5)


finite = st.floats(allow_nan=False, allow_infinity=False, width=32)
leaves = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**31), max_value=2**31 - 1),
    finite,
    st.text(max_size=8),
    st.integers(min_value=-(2**15), max_value=2**15).map(np.int32),
    finite.map(np.float32),
    st.lists(finite, max_size=4).map(lambda values: np.asarray(values, dtype=np.float64)),
)
nested = st.recursive(
    leaves,
    lambda inner: st.one_of(
        st.lists(inner, max_size=4),
        st.tuples(inner, inner),
        st.dictionaries(st.text(max_size=6), inner, max_size=4),
    ),
    max_leaves=12,
)


@given(nested)
def test_anything_written_to_a_job_file_is_plain_json(value: object) -> None:
    """7787faaa: numpy numbers and arrays reach a job file as JSON, and
    converting twice changes nothing."""
    plain = to_jsonable(value)
    text = json.dumps(plain, allow_nan=False)
    assert json.loads(text) == plain
    assert to_jsonable(plain) == plain
