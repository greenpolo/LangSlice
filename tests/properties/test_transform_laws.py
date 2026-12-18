"""The laws of the geometry primitives: images, transforms and resampling.

Composition is function composition, an inverse undoes its transform, and
resampling through the identity gives the image back, labels bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    DisplacementField,
    resample,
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


def _points(draw: st.DrawFn, dimension: int) -> np.ndarray:
    return draw(arrays(np.float64, (5, dimension), elements=entries))


@given(st.data(), dimensions)
def test_composition_applies_the_inner_transform_first(data: st.DataObject, dims: int) -> None:
    outer, inner = data.draw(square_affines(dims)), data.draw(square_affines(dims))
    points = _points(data.draw, dims)
    expected = outer.transform_points(inner.transform_points(points))
    assert np.allclose((outer @ inner).transform_points(points), expected, atol=1e-9)
    chained = CompositeTransform((inner, CompositeTransform((outer,))))
    assert len(chained.transforms) == 2
    assert np.allclose(chained.transform_points(points), expected, atol=1e-9)


@given(st.data(), dimensions)
def test_an_inverse_undoes_its_transform(data: st.DataObject, dims: int) -> None:
    first, second = data.draw(square_affines(dims)), data.draw(square_affines(dims))
    points = _points(data.draw, dims)
    both = CompositeTransform((first, second))
    assert np.allclose(
        both.inverse().transform_points(both.transform_points(points)), points, atol=1e-7
    )


@given(st.data())
def test_a_planes_inverse_projects_atlas_points_onto_it(data: st.DataObject) -> None:
    plane = data.draw(embeddings())
    points = _points(data.draw, 2)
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
    points = _points(data.draw, 2)
    moved = forward.transform_points(points)
    assert np.allclose(moved, points + shift)
    assert np.allclose(forward.inverse().transform_points(moved), points)


def test_a_field_without_an_inverse_says_so() -> None:
    grid = Image.from_spacing(np.zeros((2, 2, 2)), spacing=(1.0, 1.0))
    with pytest.raises(ValueError, match="no inverse"):
        DisplacementField(grid).inverse()


@given(
    arrays(
        np.uint32,
        st.tuples(st.integers(1, 9), st.integers(1, 9)),
        elements=st.integers(0, 2**32 - 1),
    ),
    st.data(),
)
def test_resampling_labels_through_the_identity_gives_them_back_bit_for_bit(
    labels: np.ndarray, data: st.DataObject
) -> None:
    spacing = data.draw(st.tuples(st.floats(0.5, 30.0), st.floats(0.5, 30.0)))
    image = Image.from_spacing(labels, spacing=spacing, origin=(5.0, -2.0))
    out = resample(image, AffineTransform.identity(2), image, order=0)
    assert out.array.dtype == np.uint32
    assert np.array_equal(out.array, labels)
    smooth = resample(
        image.with_array(labels.astype(np.float64)), AffineTransform.identity(2), image, order=1
    )
    assert np.allclose(smooth.array, labels, rtol=0, atol=1e-12 * max(1.0, float(labels.max())))


@given(arrays(np.uint32, (4, 5, 6), elements=st.integers(2**24, 2**32 - 1)))
def test_a_volume_shifted_by_whole_voxels_gathers_the_neighbouring_labels(
    labels: np.ndarray,
) -> None:
    volume = Image.from_spacing(labels, spacing=(25.0, 25.0, 25.0))
    shifted = resample(volume, AffineTransform.identity(3), volume, order=0)
    assert np.array_equal(shifted.array, labels)
    step = np.eye(4)
    step[0, 3] = 25.0
    moved = resample(volume, AffineTransform(step), volume, order=0, fill=0)
    assert np.array_equal(moved.array[:, :, :-1], labels[:, :, 1:])
    assert not moved.array[:, :, -1].any()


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
    from langslice.core.sections.renders import _ROTATE_OPS as ROTATE_OPS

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
    moved = AffineTransform(orientation_matrix(size, rotation, flip)).transform_points(
        image.index_grid()
    )
    cols, rows = np.rint(moved[..., 0]).astype(int), np.rint(moved[..., 1]).astype(int)
    assert np.array_equal(shown[rows, cols], ids)
    on_fractions = pixel_fraction_map(turned(size, rotation)) @ orientation_matrix(
        size, rotation, flip
    )
    assert np.allclose(
        on_fractions, orientation_fractions(rotation, flip) @ pixel_fraction_map(size)
    )


def test_a_grid_pickles_as_its_shape_and_comes_back_the_same() -> None:
    """A worker process gets an atlas volume's grid as its shape, not as every voxel."""
    import pickle

    affine = np.diag([25.0, 25.0, 25.0, 1.0])
    grid = Image.grid((528, 320, 456), affine)
    sent = pickle.dumps(grid)
    back = pickle.loads(sent)
    assert len(sent) < 10_000
    assert back.shape == grid.shape and np.array_equal(back.affine, grid.affine)
    assert not any(back.array.strides)
    pixels = Image(np.arange(12.0).reshape(3, 4), np.eye(3))
    assert np.array_equal(pickle.loads(pickle.dumps(pixels)).array, pixels.array)
