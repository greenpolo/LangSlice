"""The laws of the geometry types, for every input and not one: composition is function
composition, an inverse undoes its transform, a nearest read keeps labels bit for bit, the one
orientation moves pixels where the renders turn them, affine parameters read back from the matrix
they built, a landmark warp passes through its landmarks and chained warps keep their chain."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from PIL import Image as PILImage
from scipy.spatial import QhullError

from langslice.core.geometry.affine import (
    decompose_affine,
    orientation_fractions,
    orientation_matrix,
    pixel_fraction_map,
    turned,
)
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import resampled
from langslice.core.geometry.thin_plate import ThinPlateKernel
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    DisplacementField,
)
from langslice.core.geometry.triangulation import DegenerateMeshError, PiecewiseAffine
from langslice.core.geometry.warp_fields import compose_forward, compose_inverse

WELL_CONDITIONED = 1e3
SLIVER_AREA = 1e-3
RENDER_TURNS = {
    90: PILImage.Transpose.ROTATE_90,
    180: PILImage.Transpose.ROTATE_180,
    270: PILImage.Transpose.ROTATE_270,
}
dimensions = st.sampled_from([2, 3])
entries = st.floats(min_value=-3.0, max_value=3.0, allow_nan=False)
angles = st.floats(min_value=-179.0, max_value=179.0, allow_nan=False)
scales = st.floats(min_value=0.2, max_value=5.0, allow_nan=False)
shears = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)
points = st.tuples(
    st.floats(min_value=-10.0, max_value=10.0), st.floats(min_value=-10.0, max_value=10.0)
)
slopes = st.lists(st.floats(min_value=-0.1, max_value=0.1), min_size=4, max_size=4)
shifts = st.tuples(st.floats(-0.1, 0.1), st.floats(-0.1, 0.1))


@st.composite
def affines(draw: st.DrawFn, rows: int, cols: int) -> AffineTransform:
    numbers = draw(st.lists(entries, min_size=rows * (cols + 1), max_size=rows * (cols + 1)))
    held = np.array(numbers).reshape(rows, cols + 1)
    assume(np.linalg.cond(held[:, :-1]) < WELL_CONDITIONED)
    return AffineTransform(homogeneous(held[:, :-1], held[:, -1]))


def drawn_points(data: st.DataObject, dimension: int) -> np.ndarray:
    return data.draw(arrays(np.float64, (5, dimension), elements=entries))


@given(st.data(), dimensions)
def test_composition_applies_the_inner_transform_first_and_an_inverse_undoes_it(
    data: st.DataObject, dims: int
) -> None:
    outer, inner = data.draw(affines(dims, dims)), data.draw(affines(dims, dims))
    held = drawn_points(data, dims)
    expected = outer.transform_points(inner.transform_points(held))
    assert np.allclose((outer @ inner).transform_points(held), expected, atol=1e-9)
    chained = CompositeTransform((inner, CompositeTransform((outer,))))
    assert len(chained.transforms) == 2
    assert np.allclose(chained.transform_points(held), expected, atol=1e-9)
    back = chained.inverse().transform_points(chained.transform_points(held))
    assert np.allclose(back, held, atol=1e-7)


@given(st.data())
def test_a_planes_inverse_projects_atlas_points_onto_it(data: st.DataObject) -> None:
    plane = data.draw(affines(3, 2))
    held = drawn_points(data, 2)
    on = plane.transform_points(held)
    assert np.allclose(plane.inverse().transform_points(on), held, atol=1e-7)
    off = on + data.draw(arrays(np.float64, (5, 3), elements=entries))
    residual = off - plane.transform_points(plane.inverse().transform_points(off))
    assert np.allclose(residual @ plane.matrix[:3, :2], 0.0, atol=1e-7)


@given(st.data())
def test_a_displacement_field_and_its_inverse_field_cancel(data: st.DataObject) -> None:
    shift = np.array(data.draw(st.lists(entries, min_size=2, max_size=2)))
    grid = Image.from_spacing(np.zeros((6, 7, 2)), spacing=(2.0, 3.0), origin=(1.0, -1.0))
    forward = DisplacementField(
        grid.with_array(np.broadcast_to(shift, (6, 7, 2))),
        grid.with_array(np.broadcast_to(-shift, (6, 7, 2))),
    )
    held = drawn_points(data, 2)
    moved = forward.transform_points(held)
    assert np.allclose(moved, held + shift)
    assert np.allclose(forward.inverse().transform_points(moved), held)
    with pytest.raises(ValueError, match="no inverse"):
        DisplacementField(grid).inverse()


@given(arrays(np.uint32, (4, 5, 6), elements=st.integers(2**24, 2**32 - 1)))
def test_labels_read_nearest_keep_every_id_and_move_by_whole_voxels(labels: np.ndarray) -> None:
    volume = Image.from_spacing(labels, spacing=(25.0, 25.0, 25.0))
    index = volume.index_grid()
    assert np.array_equal(volume.values(index, order=0), labels)
    moved = volume.values(index + np.array([1.0, 0.0, 0.0]), order=0, fill=0)
    assert moved.dtype == np.uint32
    assert np.array_equal(moved[:, :, :-1], labels[:, :, 1:]) and not moved[:, :, -1].any()
    plane = Image(labels[0], np.eye(3))
    shifted = AffineTransform(np.array([[1.0, 0, 1], [0, 1, 0], [0, 0, 1]]))
    warped = resampled(plane, shifted, plane, order=0)
    assert warped.dtype == np.uint32 and np.array_equal(warped[:, :-1], labels[0][:, 1:])


@given(
    st.tuples(st.integers(1, 7), st.integers(1, 7)),
    st.sampled_from([0, 90, 180, 270]),
    st.booleans(),
)
def test_the_one_orientation_moves_pixels_where_the_renders_turn_them(
    size: tuple[int, int], rotation: int, flip: bool
) -> None:
    """A section turned by ``rotation_deg`` is drawn as PIL's turn of that many degrees."""
    width, height = size
    ids = np.arange(width * height, dtype=np.int32).reshape(height, width)
    drawn = PILImage.fromarray(ids, mode="I")
    if rotation:
        drawn = drawn.transpose(RENDER_TURNS[rotation])
    if flip:
        drawn = drawn.transpose(PILImage.Transpose.FLIP_LEFT_RIGHT)
    shown = np.asarray(drawn)
    assert shown.shape[::-1] == turned(size, rotation)
    matrix = orientation_matrix(size, rotation, flip=flip)
    moved = AffineTransform(matrix).transform_points(
        Image.grid((height, width), np.eye(3)).index_grid()
    )
    cols, rows = np.rint(moved[..., 0]).astype(int), np.rint(moved[..., 1]).astype(int)
    assert np.array_equal(shown[rows, cols], ids)
    on_fractions = pixel_fraction_map(turned(size, rotation)) @ matrix
    assert np.allclose(
        on_fractions, orientation_fractions(rotation, flip=flip) @ pixel_fraction_map(size)
    )


@given(angles, scales, scales, shears, st.booleans())
def test_the_affine_parameters_read_back_from_the_matrix_they_built(
    rotation: float, scale_x: float, scale_y: float, shear: float, mirrored: bool
) -> None:
    """A reflection reads back as one, never as a rotation."""
    signed_y = -scale_y if mirrored else scale_y
    cos, sin = math.cos(math.radians(rotation)), math.sin(math.radians(rotation))
    linear = np.array([[cos, sin], [-sin, cos]]) @ np.array(
        [[scale_x, shear * scale_x], [0, signed_y]]
    )
    read = decompose_affine(np.column_stack([linear, [3.0, -2.0]]))
    assert read.mirrored is mirrored
    assert math.isclose(read.scale_x, scale_x, abs_tol=1e-3)
    assert math.isclose(read.scale_y, signed_y, abs_tol=1e-3)
    assert math.isclose(read.shear, shear, abs_tol=1e-3)
    assert abs((read.rotation_deg - rotation + 180.0) % 360.0 - 180.0) < 2e-3


@given(st.lists(points, min_size=5, max_size=12, unique=True), st.data())
def test_a_thin_plate_spline_passes_through_its_landmarks(
    source: list[tuple[float, float]], data: st.DataObject
) -> None:
    """A landmark warp puts every landmark on its target, and landmarks an exact affine moved
    give that affine everywhere."""
    moves = data.draw(st.lists(points, min_size=len(source), max_size=len(source)))
    start = np.asarray(source)
    target = start + 0.02 * np.asarray(moves)
    try:
        spline = ThinPlateKernel(start, target, max_points=64)
    except ValueError:
        assume(False)
        return
    assert np.allclose(spline.forward(start), target, atol=1e-5)
    linear = np.eye(2) + 0.1 * np.asarray(moves[0] + moves[1]).reshape(2, 2) / 10.0
    tilted = ThinPlateKernel(start, start @ linear.T, max_points=64)
    probes = np.asarray(moves) * 2.0
    assert np.allclose(tilted.forward(probes), probes @ linear.T, atol=1e-4)


@given(st.lists(points, min_size=4, max_size=10, unique=True), st.data())
def test_a_triangulation_and_its_inverse_undo_each_other(
    source: list[tuple[float, float]], data: st.DataObject
) -> None:
    """Every landmark lands on its target and the inverse uses the same triangles as the
    forward map."""
    start = np.asarray(source)
    spread = float(np.ptp(start, axis=0).min())
    assume(spread > 1.0)
    moves = data.draw(st.lists(points, min_size=len(source), max_size=len(source)))
    target = start + 0.01 * spread * np.asarray(moves)
    try:
        mesh = PiecewiseAffine(start, target)
    except (DegenerateMeshError, QhullError):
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
    st.integers(min_value=12, max_value=30),
    st.integers(min_value=12, max_value=30),
    st.floats(min_value=0.02, max_value=0.1),
    st.tuples(slopes, shifts),
    st.tuples(slopes, shifts),
)
def test_two_warps_compose_through_the_second_at_the_first_ones_target(
    height: int,
    width: int,
    mm_per_px: float,
    step: tuple[list[float], tuple[float, float]],
    previous: tuple[list[float], tuple[float, float]],
) -> None:
    """Where the step takes a point (its field over the millimetres per pixel) the previous
    field is read and the two are added; the inverse chain reads the other way round. The
    fields are ramps, which bilinear sampling reads exactly."""
    rows, cols = np.indices((height, width), dtype=np.float64)
    pixels = np.stack([cols, rows], axis=-1)

    def ramp(at_px: np.ndarray, slope: list[float], shift: tuple[float, float]) -> np.ndarray:
        return at_px @ np.reshape(slope, (2, 2)).T * mm_per_px + np.asarray(shift)

    fields = [ramp(pixels, *held).astype(np.float32) for held in (step, previous)]
    for (first, second), composed in (
        ((0, 1), compose_forward(fields[0], fields[1], mm_per_px)),
        ((1, 0), compose_inverse(fields[0], fields[1], mm_per_px)),
    ):
        landing = pixels + fields[first] / mm_per_px
        inside = (landing >= 0).all(axis=-1) & (landing <= [width - 1, height - 1]).all(axis=-1)
        chained = fields[first] + ramp(landing, *(step, previous)[second])
        assert inside.any()
        assert np.allclose(composed[inside], chained[inside], atol=1e-4)
