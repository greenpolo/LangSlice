"""Atlas planes: one plane or many, their geometry and what they sample.

:class:`~langslice.core.atlas.planes.AtlasPlanes` is the one place a plane
through the atlas is derived. These tests hold that a batch of planes reads
what each plane reads alone, that points read what scipy reads at the voxel
indices the plane's own map gives them, on the CPU and with torch, that a
flat plane on the voxel grid is that voxel plane, and that hemispheres and
areas follow the atlas's axes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from langslice.core.atlas import planes as planes_module
from langslice.core.atlas.load import voxel_plane
from langslice.core.atlas.planes import AtlasPlanes, SlicePlane, plane_axes
from langslice.core.atlas.regions import RegionSet
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.geometry.placement import Placement
from langslice.core.space import PLANES, Plane, atlas_space_context
from langslice.core.stack.deformable_record import placement_from_json, placement_json
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, slab_job

SHAPE = (14, 10, 12)
RESOLUTION_UM = (40.0, 50.0, 25.0)
TILTED = (0.21, 7.0, -4.0)
BIG_ID = 484682516


class Varied:
    """A small atlas that differs along every axis, with unequal voxels and
    an id float32 cannot hold."""

    atlas_name = "varied"
    resolution = RESOLUTION_UM

    def __init__(self, orientation: str) -> None:
        random = np.random.default_rng(3)
        self.orientation = orientation
        self.template = random.uniform(1.0, 200.0, SHAPE).astype(np.float32)
        self.annotation = random.integers(0, 5, SHAPE).astype(np.uint32)
        self.annotation[self.annotation == 4] = BIG_ID


def atlas(orientation: str = "asr") -> Any:
    return Varied(orientation)


def grid_xy(planes: AtlasPlanes) -> np.ndarray:
    rows, columns = planes.grid_shape
    y, x = np.mgrid[0:rows, 0:columns]
    return np.stack([x, y], axis=-1).astype(np.float64)


def scattered(planes: AtlasPlanes, count: int = 300) -> np.ndarray:
    """Points over the native grid and a margin outside it."""
    rows, columns = planes.grid_shape
    return np.random.default_rng(5).uniform([-2.0, -2.0], [columns + 1.0, rows + 1.0], (count, 2))


def at_index(volume: np.ndarray, planes: AtlasPlanes, xy: np.ndarray, order: int) -> np.ndarray:
    """*volume* read by scipy at the voxel indices the plane's own map gives *xy*."""
    to_index = planes.pixel_to_index()
    index = to_index[:, 0, None] * xy[:, 0] + to_index[:, 1, None] * xy[:, 1] + to_index[:, 2, None]
    return map_coordinates(volume, index, order=order, mode="constant", cval=0.0)


class Halves:
    """Two regions for a plane to count: every labelled voxel, and the same
    in the left hemisphere only."""

    sides = (None, "left")

    def membership(self, ids: np.ndarray) -> np.ndarray:
        return np.repeat((ids > 0)[:, None], 2, axis=1)


@pytest.mark.parametrize("plane", PLANES)
def test_a_batch_of_planes_reads_what_each_plane_reads_alone(plane: Plane) -> None:
    held = atlas()
    positions = np.array([[0.12, 0.2], [0.26, 0.31]])
    pitches = np.array([0.0, 6.0])
    many = AtlasPlanes.at(held, plane, positions, pitches, -3.0)
    assert many.batch_shape == (2, 2)
    xy = scattered(many)
    for what in ("template", ANNOTATION):
        whole, points = many.sample(what), many.sample(what, xy=xy)
        assert whole.shape == (2, 2, *many.grid_shape) and points.shape == (2, 2, len(xy))
        for i in range(2):
            for j in range(2):
                one = AtlasPlanes.at(held, plane, positions[i, j], pitches[j], -3.0)
                assert one.batch_shape == ()
                assert np.array_equal(whole[i, j], one.sample(what))
                assert np.array_equal(points[i, j], one.sample(what, xy=xy))
                assert np.array_equal(many[i, j].sample(what), one.sample(what))
    assert np.array_equal(
        many.pixel_to_index()[1, 0],
        AtlasPlanes.at(held, plane, positions[1, 0], pitches[0], -3.0).pixel_to_index(),
    )


@pytest.mark.parametrize("plane", PLANES)
def test_points_read_what_scipy_reads_at_the_planes_own_indices(plane: Plane) -> None:
    held = atlas()
    planes = AtlasPlanes.at(held, plane, *TILTED)
    xy = scattered(planes)
    assert np.allclose(
        planes.sample("template", xy=xy), at_index(held.template, planes, xy, 1), atol=1e-4
    )
    assert np.array_equal(
        planes.sample(ANNOTATION, xy=xy), at_index(held.annotation, planes, xy, 0)
    )
    assert BIG_ID in planes.sample(ANNOTATION)
    grid = grid_xy(planes)
    assert np.array_equal(planes.sample("template", xy=grid), planes.sample("template"))
    assert np.array_equal(planes.sample(ANNOTATION, xy=grid), planes.sample(ANNOTATION))
    own = np.asarray(held.template) * 2.0
    assert np.allclose(planes.sample(own, xy=xy), 2.0 * planes.sample("template", xy=xy))


@pytest.mark.parametrize("plane", PLANES)
def test_a_flat_plane_on_the_grid_is_its_voxel_plane(plane: Plane) -> None:
    held = atlas()
    normal = plane_axes(held, plane)[0]
    position_mm = 3 * RESOLUTION_UM[normal] / 1000.0
    planes = AtlasPlanes.at(held, plane, position_mm)
    assert np.array_equal(planes.sample("template"), voxel_plane(held.template, held, 3, plane))
    assert np.array_equal(planes.sample(ANNOTATION), voxel_plane(held.annotation, held, 3, plane))
    xy = grid_xy(planes)
    assert np.array_equal(planes.sample("template", xy=xy), planes.sample("template"))
    with pytest.raises(ValueError, match="out of range"):
        AtlasPlanes.at(held, plane, -1.0).sample("template")
    with pytest.raises(ValueError, match="finite"):
        AtlasPlanes.at(held, plane, float("nan"))


def test_each_plane_may_have_points_of_its_own() -> None:
    held = atlas()
    planes = AtlasPlanes.at(held, "coronal", [0.12, 0.2, 0.3], 5.0)
    shared = scattered(planes, 40)
    own = np.stack([shared, shared + 0.5, shared - 1.25])
    values = planes.sample("template", xy=own, xy_per_plane=True)
    assert values.shape == (3, 40)
    for k in range(3):
        assert np.array_equal(values[k], planes[k].sample("template", xy=own[k]))
    with pytest.raises(ValueError, match="xy_per_plane"):
        planes.sample("template", xy=shared, xy_per_plane=True)
    with pytest.raises(ValueError, match="native pixels"):
        planes.sample("template", xy=np.zeros((4, 3)))


def test_pixels_map_to_micrometres_as_the_resolution_says() -> None:
    held = atlas()
    planes = AtlasPlanes.at(held, "horizontal", *TILTED)
    to_um, to_index = planes.pixel_to_um(), planes.pixel_to_index()
    assert np.allclose(to_um, np.diag(RESOLUTION_UM) @ to_index)
    swapped = planes.pixel_to_index("row_col")
    assert np.array_equal(swapped[:, [1, 0, 2]], to_index)
    xy = scattered(planes, 20)
    points = planes.points_um(xy)
    assert points.shape == (20, 3)
    assert np.allclose(points, (to_um @ np.column_stack([xy, np.ones(20)]).T).T)
    x_um, y_um = planes.px_um
    assert np.isclose(np.linalg.norm(to_um[:, 0]), x_um)
    assert np.isclose(np.linalg.norm(to_um[:, 1]), y_um)
    grid = planes.index_grid()
    assert np.allclose(grid[:, 2, 5], to_index @ np.array([5.0, 2.0, 1.0]))
    assert "horizontal" in repr(planes) and "pitch 7" in repr(planes)


@pytest.mark.parametrize(("orientation", "left_is_high"), [("asr", True), ("asl", False)])
def test_the_left_hemisphere_follows_the_atlas_axes(orientation: str, left_is_high: bool) -> None:
    held = atlas(orientation)
    planes = AtlasPlanes.at(held, "coronal", 0.2, 3.0, 9.0)
    assert planes.left_is_high_index is left_is_high
    axis = atlas_space_context(held).ml_axis_index
    ml = planes.index_grid()[axis]
    high = ml >= SHAPE[axis] / 2 - 0.5
    left = planes.left_hemisphere()
    assert np.array_equal(left, high if left_is_high else ~high)
    assert left.any() and (~left).any()
    xy = grid_xy(planes)
    assert np.array_equal(planes.left_hemisphere(xy), left)


def test_areas_count_a_regions_pixels_on_each_plane() -> None:
    held = atlas()
    planes = AtlasPlanes.at(held, "coronal", [0.12, 0.3], [0.0, 8.0])
    areas = planes.areas_mm2(Halves())
    assert areas.shape == (2, 2)
    x_um, y_um = planes.px_um
    for k in range(2):
        labelled = planes[k].sample(ANNOTATION) > 0
        left = planes[k].left_hemisphere()
        assert np.isclose(areas[k, 0], labelled.sum() * x_um * y_um / 1e6)
        assert np.isclose(areas[k, 1], (labelled & left).sum() * x_um * y_um / 1e6)
    covered = planes.sample(Halves(), order=0)
    assert covered.shape == (2, 2, *planes.grid_shape)
    assert np.allclose(covered.sum(axis=(-1, -2)) * x_um * y_um / 1e6, areas)
    soft = planes.sample(Halves(), xy=scattered(planes, 50))
    assert soft.shape == (2, 2, 50) and soft.min() >= 0.0 and soft.max() <= 1.0 + 1e-6
    assert (soft[:, 1] <= soft[:, 0] + 1e-6).all()


def test_torch_reads_what_the_cpu_reads_and_carries_gradients() -> None:
    torch = pytest.importorskip("torch")
    held = AllenSlab()
    planes = AtlasPlanes.at(held, "coronal", [0.1, 0.16], [0.0, 5.0], 2.0)
    xy = scattered(planes, 200)
    devices = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
    for device in devices:
        tensor = torch.as_tensor(xy, dtype=torch.float64, device=device)
        for what in ("template", ANNOTATION):
            on_device = planes.sample(what, xy=tensor)
            assert torch.is_tensor(on_device) and on_device.device.type == device
            assert np.allclose(
                on_device.cpu().numpy(), planes.sample(what, xy=xy), atol=1e-4, rtol=0
            )
        covered = planes.sample(Halves(), xy=tensor)
        assert np.allclose(covered.cpu().numpy(), planes.sample(Halves(), xy=xy), atol=1e-5)
        moved = tensor.clone().requires_grad_(True)
        planes.sample("template", xy=moved).sum().backward()
        assert moved.grad is not None and bool(torch.isfinite(moved.grad).all())
        assert float(moved.grad.abs().sum()) > 0.0
    if "cuda" in devices:
        whole = planes.sample("template", device="cuda")
        assert isinstance(whole, np.ndarray)
        assert np.allclose(whole, planes.sample("template"), atol=1e-4, rtol=0)
        assert np.array_equal(planes.sample(ANNOTATION, device="cuda"), planes.sample(ANNOTATION))


def test_a_placement_is_stored_and_put_back_on_the_atlas() -> None:
    held = atlas()
    plane = SlicePlane(*TILTED)
    assert plane.angles == TILTED[1:]
    pixels_to_plane = np.array([[0.5, 0.1, 3.0], [-0.1, 0.5, 2.0], [0.0, 0.0, 1.0]])
    placement = Placement.on_pixels("horizontal", plane, pixels_to_plane, 0.05)
    assert np.allclose(placement.pixels_to_plane(0.05), pixels_to_plane, atol=1e-12)
    planes = placement.on(held)
    direct = AtlasPlanes.at(held, "horizontal", *TILTED).sample()
    assert np.array_equal(planes.sample("template"), direct)
    assert planes.slice_planes() == (plane,)
    many = AtlasPlanes.at(held, "coronal", [0.12, 0.2], 5.0)
    assert many.slice_planes() == (SlicePlane(0.12, 5.0), SlicePlane(0.2, 5.0))
    stored = placement_json(placement, 0.05)
    assert {key: stored[key] for key in ("position_mm", "plane", "pitch_deg", "yaw_deg")} == {
        "position_mm": 0.21,
        "plane": "horizontal",
        "pitch_deg": 7.0,
        "yaw_deg": -4.0,
    }
    back, spacing_mm = placement_from_json(stored)
    assert spacing_mm == 0.05 and back.plane == plane and back.slicing_plane == "horizontal"
    assert np.allclose(back.section_to_plane.matrix, placement.section_to_plane.matrix)
    with pytest.raises(ValueError, match="plane"):
        placement_from_json({**stored, "plane": "oblique"})


def test_plane_masks_apply_sides_and_chunked_areas_match_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    held = AllenSlab()
    planes = AtlasPlanes.at(held, "coronal", [0.1, 0.14, 0.18], [0.0, 4.0, -3.0], 2.0)
    names = ["CTX:left", "STR:right", "CTX"]
    resolved = RegionSet.of(held, names)

    per_region = planes.masks(names)
    union = planes.mask(names)
    assert per_region.dtype == np.bool_ and union.dtype == np.bool_
    assert per_region.shape == (3, 3, *planes.grid_shape)
    assert union.shape == (3, *planes.grid_shape)
    assert np.array_equal(per_region, planes.masks(resolved))
    assert np.array_equal(union, per_region.any(axis=1))
    left = planes.left_hemisphere()
    assert not (per_region[:, 0] & ~left).any()
    assert not (per_region[:, 1] & left).any()
    assert np.array_equal(per_region[:, 0], per_region[:, 2] & left)

    empty_masks = planes.masks([])
    empty_union = planes.mask([])
    assert empty_masks.shape == (3, 0, *planes.grid_shape) and empty_masks.dtype == np.bool_
    assert empty_union.shape == (3, *planes.grid_shape) and not empty_union.any()

    xy = scattered(planes, 80)
    xy_tensor = torch.as_tensor(xy, dtype=torch.float64, device="cpu")
    t_masks = planes.masks(names, xy=xy_tensor)
    t_union = planes.mask(names, xy=xy_tensor)
    assert torch.is_tensor(t_masks) and t_masks.dtype == torch.bool
    assert torch.is_tensor(t_union) and t_union.dtype == torch.bool
    assert np.array_equal(t_masks.cpu().numpy(), planes.masks(names, xy=xy))
    assert np.array_equal(t_union.cpu().numpy(), planes.mask(names, xy=xy))

    with pytest.raises(ValueError, match="picture"):
        planes.masks(["CTX:shown_left"])
    with pytest.raises(ValueError, match="picture"):
        planes.areas_mm2(["CTX:shown_left"])

    cpu_areas = planes.areas_mm2(names)
    assert cpu_areas.shape == (3, 3)
    assert np.allclose(cpu_areas, planes.areas_mm2(resolved))
    assert planes.areas_mm2([]).shape == (3, 0)

    monkeypatch.setattr(planes_module, "DEVICE_CHUNK_POINTS", int(np.prod(planes.grid_shape)))
    chunked_areas = planes.areas_mm2(names, device="cpu:0")
    assert np.allclose(chunked_areas, cpu_areas, atol=1e-10)
    if torch.cuda.is_available():
        gpu_areas = planes.areas_mm2(names, device="cuda")
        assert np.allclose(gpu_areas, cpu_areas, atol=1e-10)


def test_planes_take_section_objects_and_names() -> None:
    """Pairs round 1: ``atlas.planes(sections=)`` takes a Section as it takes its name."""
    section_name = next(iter(POSITIONS))
    with slab_job(positions=POSITIONS) as job:
        section = job.section(section_name)
        by_object = job.atlas.planes(sections=[section])
        by_name = job.atlas.planes(sections=[section_name])
        assert np.allclose(by_object.slice_planes()[0].position_mm, POSITIONS[section_name])
        assert by_object.slice_planes() == by_name.slice_planes()
