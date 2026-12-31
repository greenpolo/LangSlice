"""Atlas planes: a batch reads what each plane reads alone, points read what scipy reads at the
plane's own indices, a flat plane on the grid is its voxel plane laid out as pictures show it,
and hemispheres and region masks follow the atlas's axes."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from langslice.core.atlas.atlas import BrainAtlas
from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes, left_is_high_index, plane_axes
from langslice.core.atlas.regions import PlaneSides, RegionSet
from langslice.core.space import PLANES, Plane, shown_transposed
from tests.allen_slab import AllenSlab, toy_atlas

SHAPE = (14, 10, 12)
RESOLUTION_UM = (40.0, 50.0, 25.0)
BIG_ID = 484682516
ACROSS = {"coronal": "ml", "horizontal": "ml", "sagittal": "ap"}
DOWN = {"coronal": "dv", "horizontal": "ap", "sagittal": "dv"}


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


@pytest.mark.parametrize("plane", PLANES)
def test_a_batch_of_planes_reads_what_each_plane_reads_alone(plane: Plane) -> None:
    held = atlas()
    positions, pitches = np.array([[0.12, 0.2], [0.26, 0.31]]), np.array([0.0, 6.0])
    many = AtlasPlanes.at(held, plane, positions, pitches, -3.0)
    assert many.batch_shape == (2, 2)
    xy = scattered(many)
    for what in ("template", ANNOTATION):
        whole, points = many.sample(what), many.sample(what, xy=xy)
        assert whole.shape == (2, 2, *many.grid_shape) and points.shape == (2, 2, len(xy))
        for i, j in np.ndindex(2, 2):
            one = AtlasPlanes.at(held, plane, positions[i, j], pitches[j], -3.0)
            assert one.batch_shape == () and np.array_equal(whole[i, j], one.sample(what))
            assert np.array_equal(points[i, j], one.sample(what, xy=xy))
            assert np.array_equal(many.pixel_to_index()[i, j], one.pixel_to_index())


@pytest.mark.parametrize("plane", PLANES)
def test_points_read_what_scipy_reads_at_the_planes_own_indices(plane: Plane) -> None:
    held = atlas()
    planes = AtlasPlanes.at(held, plane, 0.21, 7.0, -4.0)
    xy = scattered(planes)
    to_index = planes.pixel_to_index()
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


@pytest.mark.parametrize("plane", PLANES)
def test_a_flat_plane_on_the_grid_is_its_voxel_plane_as_pictures_lay_it(plane: Plane) -> None:
    held = atlas()
    normal = plane_axes(held, plane)[0]
    planes = AtlasPlanes.at(held, plane, 3 * RESOLUTION_UM[normal] / 1000.0)
    for volume, what in ((held.template, "template"), (held.annotation, ANNOTATION)):
        voxels = np.take(volume, 3, axis=normal)
        shown = voxels.T if shown_transposed(plane) else voxels
        assert np.array_equal(planes.sample(what), shown)
        assert np.array_equal(planes.sample(what, order=0), shown)
    space = held.space
    axes = {"ap": space.ap_axis_index, "dv": space.dv_axis_index, "ml": space.ml_axis_index}
    across, down = axes[ACROSS[plane]], axes[DOWN[plane]]
    coords = planes.index_grid()
    rows, cols = coords.shape[1:]
    assert (rows, cols) == (SHAPE[down], SHAPE[across])
    assert np.allclose(np.diff(coords[across], axis=1), 1.0)
    assert np.allclose(np.diff(coords[down], axis=0), 1.0)
    assert np.allclose(np.diff(coords[across], axis=0), 0.0)
    for row, col in ((0, 0), (rows - 1, cols - 1)):
        assert np.allclose(planes.pixel_to_index() @ [col, row, 1.0], coords[:, row, col])
    with pytest.raises(ValueError, match="out of range"):
        AtlasPlanes.at(held, plane, -1.0).sample("template")
    with pytest.raises(ValueError, match="finite"):
        AtlasPlanes.at(held, plane, float("nan"))


def test_the_midline_runs_down_a_coronal_and_a_horizontal_picture_with_the_nose_up() -> None:
    held = atlas()
    for plane in ("coronal", "horizontal"):
        coords = AtlasPlanes.at(held, plane, 0.1).index_grid()
        assert np.ptp(coords[held.space.ml_axis_index], axis=0).max() == 0.0, plane
    ap = AtlasPlanes.at(held, "horizontal", 0.1).index_grid()[held.space.ap_axis_index]
    assert ap[0, 0] < ap[-1, 0]
    assert [shown_transposed(plane) for plane in PLANES] == [p == "sagittal" for p in PLANES]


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
    held = AllenSlab()
    planes = AtlasPlanes.at(held, "coronal", [0.1, 0.14, 0.18], [0.0, 4.0, -3.0], 2.0)
    names = ["CTX:left", "STR:right", "CTX"]
    resolved = RegionSet.of(held, names)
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
