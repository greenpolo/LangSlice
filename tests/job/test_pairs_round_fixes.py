"""Five small bugs a dogfood round found: planes by Section object, atlas layer names in the
look refusal, the ResampleToSpacing refusal under a warp, angles with some positions, copy worker
logs."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationInputs
from langslice.core.geometry.transforms import AffineTransform, DisplacementField
from langslice.engines import ResampleToSpacing
from tests.slab_job import POSITIONS, slab_job

SECTION = next(iter(POSITIONS))


def test_pairs_1_planes_take_section_objects_and_names() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        by_object = job.atlas.planes(sections=[section])
        by_name = job.atlas.planes(sections=[SECTION])
        assert np.allclose(by_object.slice_planes()[0].position_mm, POSITIONS[SECTION])
        assert by_object.slice_planes() == by_name.slice_planes()


def test_pairs_2_look_names_atlas_layers_when_borders_is_asked_as_a_layer() -> None:
    with slab_job(positions=POSITIONS) as job:
        looked = job.look(mode="section", sections=[SECTION], layers=["borders"])
    assert looked["status"] != "ok"
    assert "atlas_layers" in str(looked), looked


def test_pairs_3_regrid_refuses_a_warped_start_naming_the_default() -> None:
    field = Image(np.zeros((4, 4, 2)), np.eye(3))
    warped = DisplacementField(field) @ AffineTransform.identity(2)
    raw = RegistrationInputs(
        fixed=Image.from_spacing(np.zeros((20, 20), np.float32), (0.1, 0.1)),
        moving=Image.from_spacing(np.zeros((20, 20), np.float32), (0.1, 0.1)),
        initial_transform=warped,
    )
    with pytest.raises(ValueError, match="linear placement"):
        ResampleToSpacing(40.0)(raw)


def test_pairs_4_cutting_angles_with_some_sections_positions_are_written() -> None:
    with slab_job(positions=POSITIONS) as job:
        names = list(POSITIONS)
        before = {n: job.section(n).position_mm for n in names}
        reply = job.write(
            [job.section(names[0]).placed_at(before[names[0]] + 0.05)], angles=(2.0, 0.0)
        )
        held = job.status()["cutting_angles_deg"]
        after = {n: job.section(n).position_mm for n in names}
    assert reply.ok, reply
    assert held == {"pitch": 2.0, "yaw": 0.0}
    assert after[names[0]] == pytest.approx(before[names[0]] + 0.05)
    assert after[names[1]] == pytest.approx(before[names[1]])
