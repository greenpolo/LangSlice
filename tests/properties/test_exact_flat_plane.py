"""A position is one plane at every cutting angle, at ``position_mm / resolution`` along the
slicing axis (between voxel planes when it is), for each consumer: the plane's coordinates, its
pictures, a section's maps, a registration written and read back, and the job's plane cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from langslice.core.atlas.atlas import get_position_range_mm
from langslice.core.atlas.planes import (
    ANNOTATION,
    SNAP_TOLERANCE_VOXELS,
    AtlasPlanes,
    SlicePlane,
    plane_axes,
)
from langslice.core.geometry.placement import Placement
from langslice.core.pictures.atlas_plane import atlas_section, brain_mask, template_picture
from langslice.core.space import PLANES, Plane, shown_transposed
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, opened_again, slab_job

ATLAS = AllenSlab()
SECTIONS = list(POSITIONS)
VANISHING_ANGLE_DEG = 1e-9
LIMIT_TOLERANCE_VOXELS = 1e-6
HAIR_VOXELS = 2 * SNAP_TOLERANCE_VOXELS
ONE_GREY_LEVEL = 1
OFF_GRID_MM = (0.124, 0.126, 0.137)
FEW = settings(max_examples=6, deadline=None, suppress_health_check=list(HealthCheck))
planes = st.sampled_from(PLANES)
INSIDE = 1e-3
fractions = st.floats(min_value=INSIDE, max_value=1.0 - INSIDE, allow_nan=False)
signs = st.sampled_from((-1.0, 1.0))
off_grid_places = st.lists(
    st.integers(min_value=1, max_value=249).filter(lambda um: um % 50 != 0),
    min_size=3,
    max_size=3,
    unique=True,
).map(lambda ums: [um / 1000.0 for um in sorted(ums)])


def position_at(plane: Plane, fraction: float) -> float:
    """*fraction* of the way through the atlas along *plane*; short of the faces, where a tilt
    leaves the volume."""
    low, high = get_position_range_mm(ATLAS, plane=plane)
    return low + fraction * (high - low)


def resolution_mm(plane: Plane) -> float:
    return ATLAS.resolution[plane_axes(ATLAS, plane)[0]] / 1000.0


def voxel_plane(volume: np.ndarray, index: int, plane: Plane) -> np.ndarray:
    """Voxel plane *index* of *volume* along *plane*'s normal, laid out as a picture shows it."""
    voxels = np.take(volume, index, axis=plane_axes(ATLAS, plane)[0])
    return voxels.T if shown_transposed(plane) else voxels


def normal_index(position_mm: float, plane: Plane, pitch_deg: float = 0.0) -> float:
    """Where the plane at *position_mm* crosses the volume's centre along its normal."""
    to_index = AtlasPlanes.at(ATLAS, plane, position_mm, pitch_deg).pixel_to_index()
    rows, cols = AtlasPlanes.at(ATLAS, plane, position_mm).grid_shape
    return float(
        (to_index @ np.array([(cols - 1) / 2, (rows - 1) / 2, 1.0]))[plane_axes(ATLAS, plane)[0]]
    )


def grey(picture: Any) -> np.ndarray:
    return np.asarray(picture, dtype=np.int64)


def placement_at(position_mm: float, plane: Plane) -> Placement:
    """A flat placement of the atlas plane at *position_mm* on itself."""
    return Placement.on_pixels(plane, SlicePlane(position_mm), np.eye(3), 0.05)


@given(planes, fractions, signs, signs)
def test_a_flat_planes_coordinates_are_the_limit_of_a_tilted_planes(
    plane: Plane, fraction: float, pitch_sign: float, yaw_sign: float
) -> None:
    """Each pixel's index at (0, 0) is a vanishing tilt's, at ``position_mm / resolution``."""
    position = position_at(plane, fraction)
    tilt = (pitch_sign * VANISHING_ANGLE_DEG, yaw_sign * VANISHING_ANGLE_DEG)
    flat_planes = AtlasPlanes.at(ATLAS, plane, position, 0.0, 0.0)
    tilted = AtlasPlanes.at(ATLAS, plane, position, *tilt)
    flat, grid = flat_planes.pixel_to_index(), flat_planes.index_grid()
    near = {"atol": LIMIT_TOLERANCE_VOXELS, "rtol": 0}
    assert np.allclose(flat, tilted.pixel_to_index(), **near)
    assert np.allclose(grid, tilted.index_grid(), **near)
    normal_axis = plane_axes(ATLAS, plane)[0]
    index = position / resolution_mm(plane)
    assert np.allclose(grid[normal_axis], index, atol=SNAP_TOLERANCE_VOXELS, rtol=0)
    assert flat[normal_axis, 2] == pytest.approx(index, abs=SNAP_TOLERANCE_VOXELS)
    assert normal_index(position, plane, 1.0) == pytest.approx(index, abs=1e-9)


@given(planes, fractions, signs)
def test_a_flat_planes_pictures_are_the_limit_of_a_tilted_planes(
    plane: Plane, fraction: float, sign: float
) -> None:
    """Template (within a grey level), labels and silhouette at (0, 0) are a vanishing tilt's;
    halfway between voxel planes labels have no limit, so no position is drawn there."""
    position = position_at(plane, fraction)
    assume(abs(position / resolution_mm(plane) % 1.0 - 0.5) > HAIR_VOXELS)
    tilt = sign * VANISHING_ANGLE_DEG
    flat = template_picture(AtlasPlanes.at(ATLAS, plane, position))
    tilted = template_picture(AtlasPlanes.at(ATLAS, plane, position, tilt))
    assert np.abs(grey(flat) - grey(tilted)).max() <= ONE_GREY_LEVEL
    labels = AtlasPlanes.at(ATLAS, plane, position).sample(ANNOTATION)
    assert np.array_equal(
        labels, AtlasPlanes.at(ATLAS, plane, position, 0.0, tilt).sample(ANNOTATION)
    )
    size = (labels.shape[1], labels.shape[0])
    assert np.array_equal(
        brain_mask(AtlasPlanes.at(ATLAS, plane, position), size),
        brain_mask(AtlasPlanes.at(ATLAS, plane, position, tilt), size),
    )


@given(planes, st.integers(min_value=0, max_value=200), signs)
def test_a_position_a_hair_off_a_voxel_plane_reads_like_the_voxel_plane(
    plane: Plane, step: int, sign: float
) -> None:
    """A plane on a voxel plane (read off the grid) and its neighbour past the tolerance
    (sampled) show the same picture; at the faces the neighbour is taken inside."""
    count = ATLAS.template.shape[plane_axes(ATLAS, plane)[0]]
    index = step % count
    inward = 1.0 if index == 0 else -1.0 if index == count - 1 else sign
    on = index * resolution_mm(plane)
    beside = (index + inward * HAIR_VOXELS) * resolution_mm(plane)
    assert normal_index(on, plane) == index
    assert normal_index(beside, plane) != round(normal_index(beside, plane))
    assert (
        np.abs(
            grey(template_picture(AtlasPlanes.at(ATLAS, plane, on)))
            - grey(template_picture(AtlasPlanes.at(ATLAS, plane, beside)))
        ).max()
        <= ONE_GREY_LEVEL
    )
    assert np.array_equal(
        AtlasPlanes.at(ATLAS, plane, on).sample(ANNOTATION),
        AtlasPlanes.at(ATLAS, plane, beside).sample(ANNOTATION),
    )
    exact = voxel_plane(np.asarray(ATLAS.template), index, plane)
    span = float(np.abs(exact).max() + 1.0)
    assert np.allclose(
        AtlasPlanes.at(ATLAS, plane, on).sample(order=1), exact, atol=1e-6 * span, rtol=0
    )
    on_plane = placement_at(on, plane).on(ATLAS).sample("template")
    off_plane = placement_at(beside, plane).on(ATLAS).sample("template")
    assert np.array_equal(on_plane, exact)
    assert np.allclose(off_plane, exact, atol=1e-3 * span, rtol=0)


@given(planes, st.integers(min_value=0, max_value=200), st.floats(min_value=0.05, max_value=0.95))
def test_a_flat_plane_between_voxel_planes_lies_between_them(
    plane: Plane, step: int, part: float
) -> None:
    """Between voxel planes the image is the two mixed by distance and the labels the nearer's."""
    assume(abs(part - 0.5) > HAIR_VOXELS)
    volume = np.asarray(ATLAS.template)
    count = volume.shape[plane_axes(ATLAS, plane)[0]]
    index = step % (count - 1)
    position = (index + part) * resolution_mm(plane)
    below = voxel_plane(volume, index, plane).astype(np.float64)
    above = voxel_plane(volume, index + 1, plane).astype(np.float64)
    mixed = (1.0 - part) * below + part * above
    sampled = AtlasPlanes.at(ATLAS, plane, position).sample(order=1)
    assert np.allclose(sampled, mixed, atol=1e-3 * float(mixed.max() + 1.0), rtol=0)
    assert np.array_equal(
        AtlasPlanes.at(ATLAS, plane, position).sample(ANNOTATION),
        voxel_plane(np.asarray(ATLAS.annotation), index + (part > 0.5), plane),
    )


@given(planes, st.floats(min_value=0.51, max_value=50.0), st.booleans())
def test_a_flat_plane_outside_the_volume_is_refused(
    plane: Plane, voxels_out: float, before: bool
) -> None:
    """Every reader refuses a plane nearest a voxel plane outside; half a voxel past is read."""
    count = ATLAS.template.shape[plane_axes(ATLAS, plane)[0]]
    index = -voxels_out if before else count - 1 + voxels_out
    position = index * resolution_mm(plane)
    for read in (
        lambda: AtlasPlanes.at(ATLAS, plane, position).pixel_to_index(),
        lambda: AtlasPlanes.at(ATLAS, plane, position).index_grid(),
        lambda: AtlasPlanes.at(ATLAS, plane, position).sample(ANNOTATION),
        lambda: template_picture(AtlasPlanes.at(ATLAS, plane, position)),
    ):
        with pytest.raises(ValueError, match="out of range"):
            read()
    edge = (-0.49 if before else count - 1 + 0.49) * resolution_mm(plane)
    assert AtlasPlanes.at(ATLAS, plane, edge).pixel_to_index().shape == (3, 3)


def test_a_cached_plane_is_the_plane_of_its_own_position() -> None:
    """Two positions between the same voxel planes get their own pictures from the job's cache,
    in either order, and neither is the nearest voxel plane's."""
    with slab_job(tasks=["position", "transform"]) as job:
        again = opened_again(job)
        workspace, state = again.workspace, again.job.state
        first = [grey(atlas_section(workspace, state, mm)) for mm in OFF_GRID_MM]
        again = [grey(atlas_section(workspace, state, mm)) for mm in reversed(OFF_GRID_MM)][::-1]
        for one, other in zip(first, again, strict=True):
            assert np.array_equal(one, other)
        assert not np.array_equal(first[0], first[1])
        assert not np.array_equal(first[0], grey(atlas_section(workspace, state, 0.1)))
    for mm in OFF_GRID_MM:
        assert np.array_equal(
            AtlasPlanes.at(ATLAS, "coronal", mm).index_grid()[0], np.full((160, 228), mm / 0.05)
        )


@FEW
@given(off_grid_places)
def test_a_flat_stacks_maps_hold_each_sections_own_position(places: list[float]) -> None:
    """Every pixel of a flat section's maps is at its stored position between voxel planes."""
    with slab_job(tasks=["position", "transform"]) as job:
        placed = job.write(
            [job.section(name).placed_at(mm) for name, mm in zip(SECTIONS, places, strict=True)]
        )
        assert placed.ok, placed
        for name, mm in zip(SECTIONS, places, strict=True):
            maps = job.section_maps(name)
            along = np.asarray(maps.coords, dtype=np.float64)[..., 0]
            assert np.isfinite(along).any()
            assert np.allclose(along[np.isfinite(along)], mm * 1000.0, atol=1e-3, rtol=0)
            assert np.allclose(
                np.asarray(maps.pixel_to_atlas_um)[0], [0.0, 0.0, mm * 1000.0], atol=1e-6, rtol=0
            )


def test_an_off_grid_flat_stack_reads_back_at_the_positions_it_was_written_at() -> None:
    """A flat stack off the grid, exported to QuickNII and imported, is at the same mm again."""
    with slab_job(tasks=["position", "transform"]) as job:
        placed = job.write(
            [
                job.section(name).placed_at(mm)
                for name, mm in zip(SECTIONS, OFF_GRID_MM, strict=True)
            ]
        )
        assert placed.ok, placed
        for name, mm in zip(SECTIONS, OFF_GRID_MM, strict=True):
            along = np.asarray(job.section_maps(name).coords, dtype=np.float64)[..., 0]
            assert np.allclose(along[np.isfinite(along)], mm * 1000.0, atol=1e-3, rtol=0)
        job.export("quicknii")
        file = Path(job.folder, "exports", "quicknii.json")
        with slab_job(registration=file, tasks=["nonlinear"]) as again:
            again.export("quicknii")
            again.export("registration")
            held = json.loads(Path(again.folder, "registration.json").read_text(encoding="utf-8"))
            read = {entry["id"]: entry for entry in held["sections"]}
            for name, mm in zip(SECTIONS, OFF_GRID_MM, strict=True):
                plane = read[name]["plane"]
                assert plane["position_mm"] == pytest.approx(mm, abs=1e-6), file.name
                assert (plane["pitch_deg"], plane["yaw_deg"]) == (0.0, 0.0)
                along = np.asarray(again.section_maps(name).coords, dtype=np.float64)[..., 0]
                assert np.allclose(along[np.isfinite(along)], mm * 1000.0, atol=1e-3, rtol=0)
