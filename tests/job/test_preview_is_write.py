"""What is written is what was looked at, in its own job: a candidate's plane goes with it and
with its section alone, and a saved batch, an engine call and a write each keep to one job."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice import Registrations, engines
from langslice.core.refusal import RefusedError
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s0.png"


def test_a_candidate_writes_its_plane_its_section_alone_taking_its_angles() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        assert job.write([section.transform_from(section.fixed_to_moving, position_mm=0.12)]).ok
        assert job.section(SECTION).position_mm == pytest.approx(0.12)
        tilted = job.section(SECTION).transform_from(job.section(SECTION).fixed_to_moving)
        assert job.write([tilted.at(angles=(4.0, 0.0))]).ok
        assert job.section(SECTION).angles == (4.0, 0.0)
        assert job.section("s1.png").angles == (0.0, 0.0)
        clash = job.write(
            [job.section("s1.png").placed_at(0.15).at(angles=(2.0, 0.0))], angles=(0.0, 0.0)
        )
        assert "angles" in clash.failed()[0]["message"]


def test_registrations_engine_calls_and_writes_keep_to_one_job(tmp_path: Path) -> None:
    with slab_job(positions=POSITIONS) as first, slab_job(positions=POSITIONS) as second:
        section = first.section(SECTION)
        path = section.placed_at(0.12).save(tmp_path / "batch.pkl")
        assert not list(tmp_path.glob("*.part"))
        assert Registrations.load(path, first)[0].position_mm == 0.12
        with pytest.raises(RefusedError, match="holds registrations of the job in"):
            Registrations.load(path, second)
        with pytest.raises(RefusedError, match="call the engine once per job"):
            elastix([section, second.section(SECTION)])
        with pytest.raises(RefusedError, match="call the engine once per job"):
            engines.spomialign([section, second.section(SECTION)])
        with pytest.raises(RefusedError, match="registrations of another job's sections"):
            first.write([second.section(SECTION).placed_at(0.12)])
        for wrong in ([], SECTION, [SECTION], [section, SECTION]):
            with pytest.raises(RefusedError, match="sections is a Section or a list"):
                engines.register(wrong, engines.ElastixAffineRegistration())
