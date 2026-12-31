"""What an agent scripting a real brain needed: objects that document their fields, a write of
cutting angles alone that says so, and pictures and fits at other planes that write nothing."""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

import langslice
from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.atlas.regions import PlaneSides, Region, RegionSet
from langslice.core.pictures.picture import Picture
from langslice.job.registration import REGISTRATIONS
from langslice.job.section import Section
from tests.refusals import refused
from tests.registration_calls import elastix
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS


def test_every_object_a_script_gets_back_documents_its_fields() -> None:
    missing = [
        f"{cls.__name__}.{field.name}"
        for cls in (AtlasPlanes, RegionSet, Region, PlaneSides, Picture, *REGISTRATIONS)
        for field in dataclasses.fields(cls)
        if not field.name.startswith("_")
        and not re.search(rf"(?<!\w){re.escape(field.name)}(?!\w)", inspect.getdoc(cls) or "")
    ]
    assert not missing, "Say what each field holds in its class docstring:\n" + "\n".join(missing)
    bare = [
        name
        for name, held in vars(Section).items()
        if isinstance(held, property) and not name.startswith("_") and not held.__doc__
    ]
    assert not bare, f"Say what each Section property holds: {bare}"


def test_writing_only_cutting_angles_says_so(images: Path) -> None:
    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, tasks=["position"]) as job:
        reply = job.write([], angles=(1.0, 0.0))
        held = job.status().cutting_angles_deg
    assert reply.ok and reply.details["angles"] == [1.0, 0.0], reply
    assert held == {"pitch": 1.0, "yaw": 0.0}


def test_atlas_pictures_take_cutting_angles_and_write_none(images: Path) -> None:
    with langslice.create_job(images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM) as job:
        before = job.status().cutting_angles_deg
        tilted = {"pitch_deg": 4.0, "yaw_deg": -3.0}
        looked = job.look(mode="atlas", positions_mm=[0.15], cutting_angles=tilted)
        with refused("cutting_angles"):
            job.look(mode="overlay", cutting_angles=tilted)
        assert job.status().cutting_angles_deg == before
    assert "yaw -3" in looked.pictures[0].caption, looked.pictures[0].caption


def test_planes_draws_one_section_beside_the_atlas_at_each_position(images: Path) -> None:
    with langslice.create_job(images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM) as job:
        name = job.sections[0].id
        tilted = {"pitch_deg": 2.0, "yaw_deg": 0.0}
        looked = job.look(
            mode="planes", sections=[name], positions_mm=[0.05, 0.15], cutting_angles=tilted
        )
        with refused():
            job.look(mode="planes", sections=[], positions_mm=[0.05])
        drawn = job.pictures.planes(name, positions_mm=[0.05, 0.1], angles=[(0, 0), (3, 0)])
    caption = looked.pictures[0].caption
    assert "one scale" in caption and "0.15 mm" in caption, caption
    assert len(drawn) == 2


@pytest.mark.slow
def test_an_affine_fit_at_a_candidate_plane_writes_nothing(images: Path) -> None:
    with langslice.create_job(
        images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM, tasks=["transform"]
    ) as job:
        section = next(iter(POSITIONS))
        before = job.status().rows
        own = job.section(section).slice_plane
        at = SlicePlane(POSITIONS[section] + 0.05, own.pitch_deg, own.yaw_deg)
        registration = elastix(job.section(section), at=at)[0]
        assert registration.picture().image.width > 0
        assert job.status().rows == before
    assert registration.kind == "affine" and registration.position_mm == at.position_mm
    assert registration.note.startswith("ElastixAffineRegistration"), registration.note
