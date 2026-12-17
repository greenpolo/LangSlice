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

from langslice.core.atlas.planes import AtlasPlanes, build_rotation_matrix
from langslice.core.geometry.affine import (
    affine_matrix,
    decompose_affine,
    denormalized_affine,
    normalized_affine,
    physical_affine_matrix,
    pixel_fraction_map,
)
from langslice.core.geometry.thin_plate import ThinPlateKernel
from langslice.core.geometry.triangulation import PiecewiseAffine
from langslice.core.jsonable import to_jsonable
from langslice.core.space import PLANES
from langslice.core.stack.record_fields import compose_forward, compose_inverse
from tests.allen_slab import AllenSlab

ATLAS = AllenSlab()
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


@given(st.lists(entries, min_size=6, max_size=6), sizes, st.tuples(entries, entries))
def test_the_six_stored_numbers_act_on_fractions_of_the_frame(
    numbers: list[float], size: tuple[int, int], pixel: tuple[float, float]
) -> None:
    """fec77a33: the six numbers are a map of fractions of the frame, so the
    pixel matrix takes a pixel to the pixel that the fractions' map takes its
    fraction to."""
    frame = np.array(size, dtype=float)
    fractions = np.array(numbers).reshape(2, 3)
    pixel_matrix = denormalized_affine(numbers, size)
    there = pixel_matrix @ np.array([*pixel, 1.0])
    expected = frame * (fractions @ np.array([*(np.array(pixel) / frame), 1.0]))
    assert np.allclose(there, expected, rtol=1e-9, atol=1e-9)


def test_the_stored_numbers_of_a_shift_and_a_slant_are_these_pixels() -> None:
    """fec77a33: on a 200 by 100 frame a stored shift of a tenth across and a
    fifth down is 20 and 20 pixels, and a stored slant of one half is a pixel
    slant of one."""
    pixels = denormalized_affine([1.0, 0.5, 0.1, 0.25, 1.0, 0.2], (200, 100))
    assert np.allclose(pixels, [[1.0, 1.0, 20.0], [0.125, 1.0, 20.0]])


@given(angles, scales, scales, shears, shifts, shifts, sizes, st.booleans())
def test_the_affine_parameters_read_back_from_the_matrix_they_built(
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
    linear = np.array(
        [
            [math.cos(math.radians(rotation)), math.sin(math.radians(rotation))],
            [-math.sin(math.radians(rotation)), math.cos(math.radians(rotation))],
        ]
    ) @ np.array([[scale_x, shear * scale_x], [0.0, signed_y]])
    centre = np.array(size) / 2.0
    assert np.allclose(matrix[:, :2], linear, atol=1e-9)
    assert np.allclose(
        matrix[:, 2], centre - linear @ centre + np.array([shift_x, shift_y]) * size, atol=1e-6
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
def test_millimetre_affine_parameters_mean_one_map_at_every_resolution(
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
    parameters = {
        "rotation_deg": rotation,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "translate_x_mm": shift_x_mm,
        "translate_y_mm": shift_y_mm,
        "shear": shear,
    }
    coarse = normalized_affine(
        physical_affine_matrix(**parameters, size=size, um_per_px=um_per_px), size
    )
    fine_size = (size[0] * finer, size[1] * finer)
    fine = normalized_affine(
        physical_affine_matrix(**parameters, size=fine_size, um_per_px=um_per_px / finer), fine_size
    )
    assert np.allclose(coarse, fine, rtol=1e-9, atol=1e-9)


def test_a_quarter_turn_is_counter_clockwise_on_screen() -> None:
    """ee62c43a: a 90 degree turn about the centre of a 100 pixel square
    takes the point ten pixels right of the centre to the point ten pixels
    above it, and a shift of a tenth of the width moves a point right by ten
    pixels."""
    turn = affine_matrix(
        rotation_deg=90.0,
        scale_x=1.0,
        scale_y=1.0,
        translate_x=0.0,
        translate_y=0.0,
        size=(100, 100),
    )
    assert np.allclose(turn @ [60.0, 50.0, 1.0], [50.0, 40.0], atol=1e-9)
    shift = affine_matrix(
        rotation_deg=0.0,
        scale_x=1.0,
        scale_y=1.0,
        translate_x=0.1,
        translate_y=0.0,
        size=(100, 100),
    )
    assert np.allclose(shift @ [60.0, 50.0, 1.0], [70.0, 50.0], atol=1e-9)


def test_a_millimetre_is_so_many_pixels_of_the_stored_numbers() -> None:
    """fec77a33: one millimetre at 10 um per pixel is 100 pixels, so on a
    200 by 100 frame the stored shift is a half across and a whole down."""
    matrix = physical_affine_matrix(
        rotation_deg=0.0,
        scale_x=1.0,
        scale_y=1.0,
        translate_x_mm=1.0,
        translate_y_mm=1.0,
        size=(200, 100),
        um_per_px=10.0,
    )
    stored = normalized_affine(matrix, (200, 100))
    assert np.allclose(stored, [1.0, 0.0, 0.5, 0.0, 1.0, 1.0])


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


def turn_about_z(degrees: float) -> np.ndarray:
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def turn_about_y(degrees: float) -> np.ndarray:
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


@given(tilts, tilts)
def test_the_pitch_turns_about_the_column_axis_and_the_yaw_about_the_row_axis(
    pitch: float, yaw: float
) -> None:
    """007acb82: with the rows along axis 1 and the columns along axis 2, a
    positive pitch is the right-handed turn about axis 2, a positive yaw the
    right-handed turn about axis 1, the yaw applied after the pitch."""
    pitch_only = build_rotation_matrix(pitch, 0.0, row_axis=1, col_axis=2)
    assert np.allclose(pitch_only, turn_about_z(pitch), atol=1e-12)
    yaw_only = build_rotation_matrix(0.0, yaw, row_axis=1, col_axis=2)
    assert np.allclose(yaw_only, turn_about_y(yaw), atol=1e-12)
    both = build_rotation_matrix(pitch, yaw, row_axis=1, col_axis=2)
    assert np.allclose(both, turn_about_y(yaw) @ turn_about_z(pitch), atol=1e-12)


@given(st.floats(min_value=0.0, max_value=1.0), tilts, tilts)
def test_a_tilted_coronal_plane_lies_where_the_turn_puts_its_pixels(
    along: float, pitch: float, yaw: float
) -> None:
    """8578a3e2: a coronal plane at an atlas position and cutting angles has
    at row r and column c the point of the plane's centre plus the turn of
    the pixel's offset from the centre, whatever the angles."""
    from langslice.core.atlas.load import get_position_range_mm

    low, high = get_position_range_mm(ATLAS, plane="coronal")
    position = low + along * (high - low)
    height, width = ATLAS.template.shape[1:]
    grid = AtlasPlanes.at(ATLAS, "coronal", position, pitch, yaw).index_grid()
    rows, cols = np.indices((height, width), dtype=float)
    offsets = np.stack(
        [np.zeros_like(rows), rows - (height - 1) / 2.0, cols - (width - 1) / 2.0], axis=0
    )
    centre = np.array(
        [position / (ATLAS.resolution[0] / 1000.0), (height - 1) / 2.0, (width - 1) / 2.0]
    )
    turn = turn_about_y(yaw) @ turn_about_z(pitch)
    expected = np.einsum("ij,jhw->ihw", turn, offsets) + centre[:, None, None]
    assert np.allclose(grid, expected, atol=1e-6)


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
    grid = AtlasPlanes.at(ATLAS, cut, position, pitch, yaw).index_grid()
    matrix = AtlasPlanes.at(ATLAS, cut, position, pitch, yaw).pixel_to_index("row_col")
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


@given(
    st.lists(points, min_size=5, max_size=12, unique=True),
    st.lists(entries, min_size=4, max_size=4),
    st.tuples(entries, entries),
    st.lists(points, min_size=1, max_size=6),
)
def test_a_thin_plate_spline_through_an_affine_is_that_affine_everywhere(
    source: list[tuple[float, float]],
    skew: list[float],
    shift: tuple[float, float],
    probes: list[tuple[float, float]],
) -> None:
    """783ea702: landmarks that an exact affine moved give the warp of that
    affine at every point, between and beyond the landmarks."""
    start = np.asarray(source)
    linear = np.eye(2) + 0.1 * np.asarray(skew).reshape(2, 2)
    target = start @ linear.T + np.asarray(shift)
    try:
        spline = ThinPlateKernel(start, target, max_points=64)
    except ValueError:
        assume(False)
        return
    assert np.allclose(
        spline.forward(np.asarray(probes)),
        np.asarray(probes) @ linear.T + np.asarray(shift),
        atol=1e-4,
    )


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
    target = start + 0.01 * spread * np.asarray(moves)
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
    assert np.allclose(mesh.map(centres), target[mesh.simplices].mean(axis=1), atol=1e-6)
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


def ramp(
    height: int, width: int, linear: np.ndarray, shift_mm: np.ndarray, mm_per_px: float
) -> np.ndarray:
    """The field ``linear @ (x, y) * mm_per_px + shift_mm``, bilinear sampling
    of which is exact."""
    rows, cols = np.indices((height, width), dtype=np.float64)
    pixels = np.stack([cols, rows], axis=-1)
    return (pixels @ linear.T * mm_per_px + shift_mm).astype(np.float32)


slopes = st.lists(st.floats(min_value=-0.1, max_value=0.1), min_size=4, max_size=4)


@given(
    st.integers(min_value=12, max_value=30),
    st.integers(min_value=12, max_value=30),
    st.floats(min_value=0.02, max_value=0.1),
    slopes,
    slopes,
    st.tuples(st.floats(-0.1, 0.1), st.floats(-0.1, 0.1)),
    st.tuples(st.floats(-0.1, 0.1), st.floats(-0.1, 0.1)),
)
def test_two_warps_compose_through_the_second_at_the_first_ones_target(
    height: int,
    width: int,
    mm_per_px: float,
    step_slope: list[float],
    previous_slope: list[float],
    step_shift: tuple[float, float],
    previous_shift: tuple[float, float],
) -> None:
    """07ae19ec: chained warps keep their chain: where the step takes a point
    (its field divided by the millimetres per pixel) the previous field is
    read, and the two fields are added; the inverse chain reads the other way
    round."""
    step = ramp(height, width, np.reshape(step_slope, (2, 2)), np.array(step_shift), mm_per_px)
    previous = ramp(
        height, width, np.reshape(previous_slope, (2, 2)), np.array(previous_shift), mm_per_px
    )
    rows, cols = np.indices((height, width), dtype=np.float64)
    pixels = np.stack([cols, rows], axis=-1)

    def chained(first: np.ndarray, second: np.ndarray, linear: np.ndarray, shift: np.ndarray):
        landing = pixels + first / mm_per_px
        inside = (
            (landing >= 0).all(axis=-1)
            & (landing[..., 0] <= width - 1)
            & (landing[..., 1] <= height - 1)
        )
        read = landing @ linear.T * mm_per_px + shift
        return first + read, inside

    forward, inside = chained(
        step, previous, np.reshape(previous_slope, (2, 2)), np.array(previous_shift)
    )
    assert inside.any()
    assert np.allclose(
        compose_forward(step, previous, mm_per_px)[inside], forward[inside], atol=1e-4
    )
    backward, inside = chained(previous, step, np.reshape(step_slope, (2, 2)), np.array(step_shift))
    assert np.allclose(
        compose_inverse(step, previous, mm_per_px)[inside], backward[inside], atol=1e-4
    )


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
