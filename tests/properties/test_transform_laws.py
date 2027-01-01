"""The laws of the geometry primitives: composition is function composition, an inverse undoes
its transform, and a nearest read keeps labels bit for bit."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import resampled
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    DisplacementField,
)

dimensions = st.sampled_from([2, 3])
entries = st.floats(min_value=-3.0, max_value=3.0, allow_nan=False)
WELL_CONDITIONED = 1e3


def _affine(draw: st.DrawFn, rows: int, cols: int) -> AffineTransform:
    numbers = draw(st.lists(entries, min_size=rows * (cols + 1), max_size=rows * (cols + 1)))
    held = np.array(numbers).reshape(rows, cols + 1)
    return AffineTransform(homogeneous(held[:, :-1], held[:, -1]))


@st.composite
def square_affines(draw: st.DrawFn, dimension: int) -> AffineTransform:
    held = _affine(draw, dimension, dimension)
    assume(np.linalg.cond(held.matrix[:-1, :-1]) < WELL_CONDITIONED)
    return held


@st.composite
def embeddings(draw: st.DrawFn) -> AffineTransform:
    held = _affine(draw, 3, 2)
    assume(np.linalg.cond(held.matrix[:-1, :-1]) < WELL_CONDITIONED)
    return held


def _points(data: st.DataObject, dimension: int) -> np.ndarray:
    return data.draw(arrays(np.float64, (5, dimension), elements=entries))


@given(st.data(), dimensions)
def test_composition_applies_the_inner_transform_first(data: st.DataObject, dims: int) -> None:
    outer, inner = data.draw(square_affines(dims)), data.draw(square_affines(dims))
    points = _points(data, dims)
    expected = outer.transform_points(inner.transform_points(points))
    assert np.allclose((outer @ inner).transform_points(points), expected, atol=1e-9)
    chained = CompositeTransform((inner, CompositeTransform((outer,))))
    assert len(chained.transforms) == 2
    assert np.allclose(chained.transform_points(points), expected, atol=1e-9)


@given(st.data(), dimensions)
def test_an_inverse_undoes_its_transform(data: st.DataObject, dims: int) -> None:
    first, second = data.draw(square_affines(dims)), data.draw(square_affines(dims))
    points = _points(data, dims)
    both = CompositeTransform((first, second))
    assert np.allclose(
        both.inverse().transform_points(both.transform_points(points)), points, atol=1e-7
    )


@given(st.data())
def test_a_planes_inverse_projects_atlas_points_onto_it(data: st.DataObject) -> None:
    plane = data.draw(embeddings())
    points = _points(data, 2)
    on = plane.transform_points(points)
    assert np.allclose(plane.inverse().transform_points(on), points, atol=1e-7)
    off = on + data.draw(arrays(np.float64, (5, 3), elements=entries))
    projected = plane.transform_points(plane.inverse().transform_points(off))
    residual = off - projected
    assert np.allclose(residual @ plane.matrix[:3, :2], 0.0, atol=1e-7)


@given(st.data())
def test_a_displacement_field_and_its_inverse_field_cancel(data: st.DataObject) -> None:
    shift = np.array(data.draw(st.lists(entries, min_size=2, max_size=2)))
    grid = Image.from_spacing(np.zeros((6, 7, 2)), spacing=(2.0, 3.0), origin=(1.0, -1.0))
    forward = DisplacementField(
        grid.with_array(np.broadcast_to(shift, (6, 7, 2))),
        grid.with_array(np.broadcast_to(-shift, (6, 7, 2))),
    )
    points = _points(data, 2)
    moved = forward.transform_points(points)
    assert np.allclose(moved, points + shift)
    assert np.allclose(forward.inverse().transform_points(moved), points)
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
    from PIL import Image as PILImage

    from langslice.core.geometry.affine import (
        orientation_fractions,
        orientation_matrix,
        pixel_fraction_map,
        turned,
    )
    from langslice.core.sections.images import _ROTATE_OPS as ROTATE_OPS

    width, height = size
    ids = np.arange(width * height, dtype=np.int32).reshape(height, width)
    drawn = PILImage.fromarray(ids, mode="I")
    if rotation:
        drawn = drawn.transpose(ROTATE_OPS[rotation])
    if flip:
        drawn = drawn.transpose(PILImage.Transpose.FLIP_LEFT_RIGHT)
    shown = np.asarray(drawn)
    assert shown.shape[::-1] == turned(size, rotation)
    image = Image.grid((height, width), np.eye(3))
    moved = AffineTransform(orientation_matrix(size, rotation, flip=flip)).transform_points(
        image.index_grid()
    )
    cols, rows = np.rint(moved[..., 0]).astype(int), np.rint(moved[..., 1]).astype(int)
    assert np.array_equal(shown[rows, cols], ids)
    on_fractions = pixel_fraction_map(turned(size, rotation)) @ orientation_matrix(
        size, rotation, flip=flip
    )
    assert np.allclose(
        on_fractions, orientation_fractions(rotation, flip=flip) @ pixel_fraction_map(size)
    )
