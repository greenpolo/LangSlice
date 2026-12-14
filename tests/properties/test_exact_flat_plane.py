"""The plane a position names is one plane at every cutting angle.

A position is ``position_mm / resolution`` along the slicing axis, between
voxel planes when it is, with the cutting angles exactly zero as with any
others. Each test states what that means for one consumer: the plane's
coordinates, its pictures, a section's maps, a registration written and read
back, and the caches that keep planes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from langslice.core.atlas.load import (
    VOXEL_PLANE_RULE,
    get_position_range_mm,
    plane_normal_index,
    voxel_plane,
    voxel_plane_index,
)
from langslice.core.atlas.planes import AtlasPlanes, PlaneCut, plane_axes
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.fits.deformable.geometry import Placement
from langslice.core.pictures.atlas_plane import atlas_section, brain_mask, template_picture
from langslice.core.space import PLANES, Plane
from langslice.handle.job import opened_behind
from tests.deformable_synthetic import SyntheticAtlas
from tests.synthetic_job import POSITIONS, synthetic_job

ATLAS = SyntheticAtlas()
SECTIONS = list(POSITIONS)
OK = "ok"
VANISHING_ANGLE_DEG = 1e-9
LIMIT_TOLERANCE_VOXELS = 1e-6
HAIR_VOXELS = 2 * VOXEL_PLANE_RULE.tolerance_voxels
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
    """The position *fraction* of the way through the atlas along *plane*.
    The drawn fractions stop short of the volume's two faces: a plane tilted
    there leaves the volume on one side, where it reads zero."""
    low, high = get_position_range_mm(ATLAS, plane=plane)
    return low + fraction * (high - low)


def resolution_mm(plane: Plane) -> float:
    return ATLAS.resolution[plane_axes(ATLAS, plane)[0]] / 1000.0


def grey(picture: Any) -> np.ndarray:
    return np.asarray(picture, dtype=np.int64)


def placement_at(position_mm: float, plane: Plane) -> Placement:
    """A flat placement of the atlas plane at *position_mm* on itself."""
    return Placement(
        atlas_name=ATLAS.atlas_name,
        cut=PlaneCut(plane, position_mm),
        atlas_to_section=np.eye(3),
        section_mm_per_px=0.05,
    )


@given(planes, fractions, signs, signs)
def test_a_flat_planes_coordinates_are_the_limit_of_a_tilted_planes(
    plane: Plane, fraction: float, pitch_sign: float, yaw_sign: float
) -> None:
    """The atlas index of every pixel of a plane at angles (0, 0) is what a
    plane tilted by a vanishing angle has, for any position in range and any
    slicing plane, and the plane sits at ``position_mm / resolution``."""
    position = position_at(plane, fraction)
    tilt = (pitch_sign * VANISHING_ANGLE_DEG, yaw_sign * VANISHING_ANGLE_DEG)
    flat = AtlasPlanes.at(ATLAS, plane, position, 0.0, 0.0).pixel_to_index("row_col")
    assert np.allclose(
        flat,
        AtlasPlanes.at(ATLAS, plane, position, tilt[0], tilt[1]).pixel_to_index("row_col"),
        atol=LIMIT_TOLERANCE_VOXELS,
        rtol=0,
    )
    grid = AtlasPlanes.at(ATLAS, plane, position, 0.0, 0.0).index_grid()
    assert np.allclose(
        grid,
        AtlasPlanes.at(ATLAS, plane, position, tilt[0], tilt[1]).index_grid(),
        atol=LIMIT_TOLERANCE_VOXELS,
        rtol=0,
    )
    normal_axis = plane_axes(ATLAS, plane)[0]
    index = position / resolution_mm(plane)
    assert np.allclose(grid[normal_axis], index, atol=1e-9, rtol=0)
    assert flat[normal_axis, 2] == pytest.approx(index, abs=1e-9)
    assert plane_normal_index(ATLAS, position, plane) == pytest.approx(index, abs=1e-12)


@given(planes, fractions, signs)
def test_a_flat_planes_pictures_are_the_limit_of_a_tilted_planes(
    plane: Plane, fraction: float, sign: float
) -> None:
    """The template, the annotation and the silhouette of a plane at angles
    (0, 0) are those of the plane tilted by a vanishing angle: the labels
    equal, the template within one grey level (the stretch to 8 bits
    truncates). Halfway between two voxel planes the labels have no limit (a
    vanishing tilt reads the nearer plane on each side of the turning axis),
    so no position is drawn there."""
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
    """A plane on a voxel plane is read off the grid and its neighbour just
    past the tolerance is sampled; the two pictures agree, so the choice
    between the two reads never shows. (At the volume's two faces the
    neighbour is taken inside: outside the volume every plane reads zero.)"""
    count = ATLAS.template.shape[plane_axes(ATLAS, plane)[0]]
    index = step % count
    inward = 1.0 if index == 0 else -1.0 if index == count - 1 else sign
    on = index * resolution_mm(plane)
    beside = (index + inward * HAIR_VOXELS) * resolution_mm(plane)
    assert voxel_plane_index(ATLAS, on, plane) == index
    assert voxel_plane_index(ATLAS, beside, plane) is None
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
    exact = voxel_plane(np.asarray(ATLAS.template), ATLAS, index, plane)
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
    """Between two voxel planes the flat plane's image is the two planes'
    mixed by the distance to each (linear sampling), and its labels are the
    nearer plane's, whichever side of halfway it lies: a position is drawn
    where it is, not on a voxel plane."""
    assume(abs(part - 0.5) > HAIR_VOXELS)
    volume = np.asarray(ATLAS.template)
    count = volume.shape[plane_axes(ATLAS, plane)[0]]
    index = step % (count - 1)
    position = (index + part) * resolution_mm(plane)
    below = voxel_plane(volume, ATLAS, index, plane).astype(np.float64)
    above = voxel_plane(volume, ATLAS, index + 1, plane).astype(np.float64)
    mixed = (1.0 - part) * below + part * above
    sampled = AtlasPlanes.at(ATLAS, plane, position).sample(order=1)
    assert np.allclose(sampled, mixed, atol=1e-3 * float(mixed.max() + 1.0), rtol=0)
    assert np.array_equal(
        AtlasPlanes.at(ATLAS, plane, position).sample(ANNOTATION),
        voxel_plane(np.asarray(ATLAS.annotation), ATLAS, index + (part > 0.5), plane),
    )


@given(planes, st.floats(min_value=0.51, max_value=50.0), st.booleans())
def test_a_flat_plane_outside_the_volume_is_refused(
    plane: Plane, voxels_out: float, before: bool
) -> None:
    """A flat plane whose nearest voxel plane is outside the volume is
    refused by every reader, as it was; half a voxel past either end is still
    read."""
    count = ATLAS.template.shape[plane_axes(ATLAS, plane)[0]]
    index = -voxels_out if before else count - 1 + voxels_out
    position = index * resolution_mm(plane)
    for read in (
        lambda: AtlasPlanes.at(ATLAS, plane, position).pixel_to_index("row_col"),
        lambda: AtlasPlanes.at(ATLAS, plane, position).index_grid(),
        lambda: AtlasPlanes.at(ATLAS, plane, position).sample(ANNOTATION),
        lambda: template_picture(AtlasPlanes.at(ATLAS, plane, position)),
    ):
        with pytest.raises(ValueError, match="out of range"):
            read()
    edge = (-0.49 if before else count - 1 + 0.49) * resolution_mm(plane)
    assert AtlasPlanes.at(ATLAS, plane, edge).pixel_to_index("row_col").shape == (3, 3)


class ChangingAtlas(SyntheticAtlas):
    """The synthetic atlas with a template that changes from one voxel plane
    to the next along the slicing axis (the synthetic template is the same on
    every plane), so two positions never share a picture."""

    def __init__(self) -> None:
        super().__init__()
        depth, _height, width = self.template.shape
        ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, None, :]
        steps = np.arange(depth, dtype=np.float32)[:, None, None]
        self.template = (self.template * (1.0 + steps * ramp)).astype(np.float32)
        self.reference = self.template


def test_a_cached_plane_is_the_plane_of_its_own_position() -> None:
    """Two positions between the same voxel planes are two planes: asking for
    one after the other, in either order, gives each its own picture from the
    job's plane cache, and none is the nearest voxel plane's."""
    with synthetic_job(ChangingAtlas(), tasks=["position", "transform"]) as job:
        workspace, state = opened_behind(job).ctx, opened_behind(job).job.state
        first = [grey(atlas_section(workspace, state, mm)) for mm in OFF_GRID_MM]
        again = [grey(atlas_section(workspace, state, mm)) for mm in reversed(OFF_GRID_MM)][::-1]
        for one, other in zip(first, again, strict=True):
            assert np.array_equal(one, other)
        assert not np.array_equal(first[0], first[1])
        assert not np.array_equal(first[0], grey(atlas_section(workspace, state, 0.1)))
    for mm in OFF_GRID_MM:
        assert np.array_equal(
            AtlasPlanes.at(ATLAS, "coronal", mm).index_grid()[0], np.full((120, 160), mm / 0.05)
        )


@FEW
@given(off_grid_places)
def test_a_flat_stacks_maps_hold_each_sections_own_position(places: list[float]) -> None:
    """On a flat stack every pixel of a section's maps is at the section's
    stored position along the slicing axis, in micrometres, for positions
    between voxel planes."""
    with synthetic_job(tasks=["position", "transform"]) as job:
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
    """A flat stack at 0.124, 0.126 and 0.137 mm on the 50 um atlas, exported
    to QuickNII and to registration.json and imported into a new job, holds
    0.124, 0.126 and 0.137 mm again, its maps at those micrometres."""
    with synthetic_job(tasks=["position", "transform"]) as job:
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
        job.export("registration")
        files = (
            Path(job.folder, "exports", "quicknii.json"),
            Path(job.folder, "registration.json"),
        )
        for file in files:
            with synthetic_job(registration=file, tasks=["nonlinear"]) as again:
                again.export("quicknii")
                again.export("registration")
                held = json.loads(
                    Path(again.folder, "registration.json").read_text(encoding="utf-8")
                )
                read = {entry["id"]: entry for entry in held["sections"]}
                for name, mm in zip(SECTIONS, OFF_GRID_MM, strict=True):
                    plane = read[name]["parameters"]["plane"]
                    assert plane["position_mm"] == pytest.approx(mm, abs=1e-6), file.name
                    assert (plane["pitch_deg"], plane["yaw_deg"]) == (0.0, 0.0)
                    along = np.asarray(again.section_maps(name).coords, dtype=np.float64)[..., 0]
                    assert np.allclose(along[np.isfinite(along)], mm * 1000.0, atol=1e-3, rtol=0)
