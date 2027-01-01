"""Atlas planes: a position is one plane at every cutting angle, at ``position_mm / resolution``
along the slicing axis, and a flat plane is read exactly (on a voxel plane, between two, refused
outside); a batch reads what each plane reads alone, points read what scipy reads at the plane's
own indices, and hemispheres and region masks follow the atlas's axes."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from scipy.ndimage import map_coordinates

from langslice.core.atlas.atlas import BrainAtlas, get_position_range_mm
from langslice.core.atlas.planes import (
    ANNOTATION,
    SNAP_TOLERANCE_VOXELS,
    AtlasPlanes,
    left_is_high_index,
    plane_axes,
)
from langslice.core.atlas.regions import PlaneSides, RegionSet
from langslice.core.pictures.atlas_plane import brain_mask, template_picture
from langslice.core.space import PLANES, Plane, shown_transposed
from tests.allen_slab import AllenSlab, toy_atlas

SLAB = AllenSlab()
SHAPE = (14, 10, 12)
RESOLUTION_UM = (40.0, 50.0, 25.0)
BIG_ID = 484682516
VANISHING_ANGLE_DEG = 1e-9
LIMIT_TOLERANCE_VOXELS = 1e-6
HAIR_VOXELS = 2 * SNAP_TOLERANCE_VOXELS
ONE_GREY_LEVEL = 1
INSIDE = 1e-3
planes_cut = st.sampled_from(PLANES)
fractions = st.floats(min_value=INSIDE, max_value=1.0 - INSIDE, allow_nan=False)
signs = st.sampled_from((-1.0, 1.0))


def atlas(orientation: str = "asr") -> BrainAtlas:
    """Differs along every axis, with unequal voxels and an id float32 cannot hold."""
    random = np.random.default_rng(3)
    template = random.uniform(1.0, 200.0, SHAPE).astype(np.float32)
    annotation = random.integers(0, 5, SHAPE).astype(np.uint32)
    annotation[annotation == 4] = BIG_ID
    return toy_atlas(template, annotation, orientation=orientation, resolution=RESOLUTION_UM)


def grid_xy(planes: AtlasPlanes) -> np.ndarray:
    y, x = np.mgrid[0 : planes.grid_shape[0], 0 : planes.grid_shape[1]]
    return np.stack([x, y], axis=-1).astype(np.float64)


def scattered(planes: AtlasPlanes, count: int = 300) -> np.ndarray:
    rows, columns = planes.grid_shape
    return np.random.default_rng(5).uniform([-2.0, -2.0], [columns + 1.0, rows + 1.0], (count, 2))


def resolution_mm(plane: Plane) -> float:
    return SLAB.resolution[plane_axes(SLAB, plane)[0]] / 1000.0


def voxel_plane(volume: np.ndarray, index: int, plane: Plane) -> np.ndarray:
    """Voxel plane *index* of *volume* along *plane*'s normal, laid out as a picture shows it."""
    voxels = np.take(volume, index, axis=plane_axes(SLAB, plane)[0])
    return voxels.T if shown_transposed(plane) else voxels


def grey(picture: object) -> np.ndarray:
    return np.asarray(picture, dtype=np.int64)


@given(planes_cut, fractions, signs, signs)
def test_a_flat_plane_is_the_limit_of_a_tilted_plane(
    plane: Plane, fraction: float, pitch_sign: float, yaw_sign: float
) -> None:
    """Each pixel's index, the template (within a grey level), the labels and the silhouette at
    (0, 0) are a vanishing tilt's, at ``position_mm / resolution``; halfway between voxel planes
    labels have no limit, so no position is drawn there."""
    low, high = get_position_range_mm(SLAB, plane=plane)
    position = low + fraction * (high - low)
    tilt = (pitch_sign * VANISHING_ANGLE_DEG, yaw_sign * VANISHING_ANGLE_DEG)
    flat, tilted = (
        AtlasPlanes.at(SLAB, plane, position),
        AtlasPlanes.at(SLAB, plane, position, *tilt),
    )
    near = {"atol": LIMIT_TOLERANCE_VOXELS, "rtol": 0}
    assert np.allclose(flat.pixel_to_index(), tilted.pixel_to_index(), **near)
    assert np.allclose(flat.index_grid(), tilted.index_grid(), **near)
    index = position / resolution_mm(plane)
    normal = flat.index_grid()[plane_axes(SLAB, plane)[0]]
    assert np.allclose(normal, index, atol=SNAP_TOLERANCE_VOXELS, rtol=0)
    assume(abs(index % 1.0 - 0.5) > HAIR_VOXELS)
    assert np.abs(grey(template_picture(flat)) - grey(template_picture(tilted))).max() <= 1
    labels = flat.sample(ANNOTATION)
    assert np.array_equal(labels, tilted.sample(ANNOTATION))
    size = (labels.shape[1], labels.shape[0])
    assert np.array_equal(brain_mask(flat, size), brain_mask(tilted, size))


@given(
    planes_cut, st.integers(min_value=0, max_value=200), st.floats(min_value=0.0, max_value=0.95)
)
def test_a_flat_plane_between_voxel_planes_lies_between_them(
    plane: Plane, step: int, part: float
) -> None:
    """Between voxel planes the image is the two mixed by distance and the labels the nearer's;
    on one it is that voxel plane."""
    assume(abs(part - 0.5) > HAIR_VOXELS)
    volume = np.asarray(SLAB.template)
    index = step % (volume.shape[plane_axes(SLAB, plane)[0]] - 1)
    planes = AtlasPlanes.at(SLAB, plane, (index + part) * resolution_mm(plane))
    below = voxel_plane(volume, index, plane).astype(np.float64)
    mixed = (1.0 - part) * below + part * voxel_plane(volume, index + 1, plane)
    sampled = planes.sample(order=1)
    assert np.allclose(sampled, mixed, atol=1e-3 * float(mixed.max() + 1.0), rtol=0)
    nearer = voxel_plane(np.asarray(SLAB.annotation), index + (part > 0.5), plane)
    assert np.array_equal(planes.sample(ANNOTATION), nearer)


@given(planes_cut, st.floats(min_value=0.51, max_value=50.0), st.booleans())
def test_a_flat_plane_outside_the_volume_is_refused(
    plane: Plane, voxels_out: float, before: bool
) -> None:
    """Every reader refuses a plane nearest a voxel plane outside; half a voxel past is read."""
    count = SLAB.template.shape[plane_axes(SLAB, plane)[0]]
    position = (-voxels_out if before else count - 1 + voxels_out) * resolution_mm(plane)
    outside = AtlasPlanes.at(SLAB, plane, position)
    for read in (
        outside.pixel_to_index,
        outside.index_grid,
        lambda: outside.sample(ANNOTATION),
        lambda: template_picture(outside),
    ):
        with pytest.raises(ValueError, match="is outside"):
            read()
    edge = (-0.49 if before else count - 1 + 0.49) * resolution_mm(plane)
    assert AtlasPlanes.at(SLAB, plane, edge).pixel_to_index().shape == (3, 3)
    with pytest.raises(ValueError, match="finite"):
        AtlasPlanes.at(SLAB, plane, float("nan"))


@pytest.mark.parametrize("plane", PLANES)
def test_a_batch_of_planes_reads_what_each_plane_reads_alone(plane: Plane) -> None:
    held = atlas()
    positions, pitches = np.array([[0.12, 0.2], [0.26, 0.31]]), np.array([0.0, 6.0])
    many = AtlasPlanes.at(held, plane, positions, pitches, -3.0)
    assert many.batch_shape == (2, 2)
    xy = scattered(many)
    for what in ("template", ANNOTATION):
        whole, at_points = many.sample(what), many.sample(what, xy=xy)
        assert whole.shape == (2, 2, *many.grid_shape) and at_points.shape == (2, 2, len(xy))
        for i, j in np.ndindex(2, 2):
            one = AtlasPlanes.at(held, plane, positions[i, j], pitches[j], -3.0)
            assert one.batch_shape == () and np.array_equal(whole[i, j], one.sample(what))
            assert np.array_equal(at_points[i, j], one.sample(what, xy=xy))
            assert np.array_equal(many.pixel_to_index()[i, j], one.pixel_to_index())


@pytest.mark.parametrize("plane", PLANES)
def test_points_read_what_scipy_reads_at_the_planes_own_indices(plane: Plane) -> None:
    """A tilted plane's pixel steps are its pixel sizes long and at right angles."""
    held = atlas()
    planes = AtlasPlanes.at(held, plane, 0.21, 7.0, -4.0)
    xy = scattered(planes)
    to_index = planes.pixel_to_index()
    steps_um = to_index[:, :2] * np.asarray(RESOLUTION_UM)[:, None]
    assert np.allclose(steps_um.T @ steps_um, np.diag(np.square(planes.px_um)), atol=1e-6)
    index = to_index[:, 0, None] * xy[:, 0] + to_index[:, 1, None] * xy[:, 1] + to_index[:, 2, None]
    linear = map_coordinates(held.template, index, order=1, mode="constant", cval=0.0)
    assert np.allclose(planes.sample("template", xy=xy), linear, atol=1e-4)
    nearest = map_coordinates(held.annotation, index, order=0, mode="constant", cval=0.0)
    assert np.array_equal(planes.sample(ANNOTATION, xy=xy), nearest)
    assert BIG_ID in planes.sample(ANNOTATION)
    for what in ("template", ANNOTATION):
        assert np.array_equal(planes.sample(what, xy=grid_xy(planes)), planes.sample(what))
    own = np.asarray(held.template) * 2.0
    assert np.allclose(planes.sample(own, xy=xy), 2.0 * planes.sample("template", xy=xy))


@pytest.mark.parametrize(("orientation", "left_is_high"), [("asr", True), ("asl", False)])
def test_the_left_hemisphere_follows_the_atlas_axes(orientation: str, left_is_high: bool) -> None:
    held = atlas(orientation)
    planes = AtlasPlanes.at(held, "coronal", 0.2, 3.0, 9.0)
    assert left_is_high_index(held) is left_is_high
    axis = held.space.ml_axis_index
    high = planes.index_grid()[axis] >= SHAPE[axis] / 2 - 0.5
    left = planes.left_hemisphere()
    assert np.array_equal(left, high if left_is_high else ~high) and left.any() and (~left).any()
    assert np.array_equal(planes.left_hemisphere(grid_xy(planes)), left)


def test_plane_masks_apply_sides() -> None:
    planes = AtlasPlanes.at(SLAB, "coronal", [0.1, 0.14, 0.18], [0.0, 4.0, -3.0], 2.0)
    names = ["CTX:left", "STR:right", "CTX"]
    resolved = RegionSet.of(SLAB, names)
    union = planes.mask(names)
    assert union.dtype == np.bool_ and union.shape == (3, *planes.grid_shape)
    assert np.array_equal(union, planes.mask(resolved))
    labels, left = planes.sample(ANNOTATION), planes.left_hemisphere()
    for k in range(3):
        per_region = resolved.masks(labels[k], PlaneSides(left[k]))
        assert np.array_equal(union[k], per_region.any(axis=0))
        assert not (per_region[0] & ~left[k]).any() and not (per_region[1] & left[k]).any()
        assert np.array_equal(per_region[0], per_region[2] & left[k])
    assert not planes.mask([]).any() and planes.mask([]).shape == (3, *planes.grid_shape)
    assert planes.mask(names, xy=scattered(planes, 80)).shape == (3, 80)
    with pytest.raises(ValueError, match="picture"):
        planes.mask(["CTX:shown_left"])
