"""A result not written yet is a registration carrying the digest of the section it was made
from; ``job.write`` lands a batch as one write, one row per registration, keeps to one job and
refuses the rows whose section changed meanwhile."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import langslice
from langslice import engines
from langslice.core.refusal import RefusedError
from langslice.job.registration import Failed
from tests.refusals import refused
from tests.registration_calls import elastix
from tests.slab_job import (
    POSITIONS,
    counted_saves,
    moved_placement,
    place_affine,
    slab_job,
)

FIRST, SECOND, THIRD = POSITIONS


def turned(section: Any) -> Any:
    """The section's placement turned by a degree and moved a little, as a transform."""
    return section.transform_from(moved_placement(section, rotate_deg=1.0, shift_mm=(0.01, 0.03)))


def test_one_write_lands_each_kind_as_one_save_and_refuses_a_row_whose_section_changed() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, list(POSITIONS))
        early = job.section(FIRST)
        bent = early.deformation_from(early.native_xy() + 1.0, digest=early.digest)
        stale = job.section(SECOND).deformation_from(job.section(SECOND).native_xy() + 1.0)
        assert job.write([turned(job.section(SECOND))]).ok
        batch = [bent, stale, job.section(THIRD).placed_at(1.45)]
        with counted_saves() as saves:
            result = job.write(batch)
        assert len(saves) == 1 and sorted(result.written) == [FIRST, THIRD]
        assert "changed while the fit ran" in result.failed()[0]["message"]
        assert job.section(FIRST).deformation and not job.section(SECOND).deformation
        assert job.section(THIRD).position_mm == 1.45


def test_a_candidate_plane_is_written_with_its_registration_and_its_section_alone() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        there = turned(job.section(FIRST)).at(position_mm=0.17, angles=(4.0, 0.0))
        saved = job.pictures.show(there.picture())[0]
        assert "NOT written" in saved.caption and "angles" in saved.caption
        with refused(match="s0.png's"):
            job.section(SECOND).overlay(there)
        assert job.write([there]).ok
        assert job.section(FIRST).position_mm == pytest.approx(0.17)
        assert job.section(FIRST).angles == (4.0, 0.0)
        assert job.section(SECOND).angles == (0.0, 0.0)
        tilted = job.section(SECOND).placed_at(0.15).at(angles=(2.0, 0.0))
        assert "angles" in job.write([tilted], angles=(0.0, 0.0)).failed()[0]["message"]


def test_the_stacks_angles_are_written_alone_or_with_some_or_all_positions() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        alone = job.write([], angles=(1.0, 0.0))
        assert alone.ok and alone.details["angles"] == [1.0, 0.0]
        partial = job.write([job.section(FIRST).placed_at(0.65)], angles=(3.0, -2.0))
        assert partial.ok and job.status().cutting_angles_deg == {"pitch": 3.0, "yaw": -2.0}
        assert job.section(SECOND).position_mm == pytest.approx(POSITIONS[SECOND])
        assert {section.angles for section in job.sections} == {(3.0, -2.0)}
        with counted_saves() as saves, job.writing():
            everywhere = [job.section(name).placed_at(mm + 0.01) for name, mm in POSITIONS.items()]
            assert job.write(everywhere, angles=(0.0, 0.0)).ok
            assert job.write([turned(job.section(FIRST))]).ok
            assert saves == []
        assert len(saves) == 1


def test_failed_fits_and_what_is_not_a_registration_are_refused() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        failed = [Failed(SECOND, None, None, RefusedError("the fit diverged"))]
        result = job.write(langslice.Registrations([job.section(FIRST).placed_at(0.17)], failed))
        assert not result.ok and result.written == [FIRST]
        assert result.failed() == [{"id": SECOND, "status": "error", "message": "the fit diverged"}]
        with counted_saves() as saves:
            with refused(match="entry 1 is a ndarray"):
                job.write([job.section(THIRD).placed_at(0.27), np.eye(3)])
            with refused(match="entry 0 is a dict"):
                job.write([{"id": THIRD, "position_mm": 0.27}])
        assert saves == [] and job.section(THIRD).position_mm != 0.27
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        with refused(match="make it at a candidate plane"):
            section.deformation_from(section.native_xy()).at(position_mm=0.2)


def test_saved_registrations_keep_their_failures_and_load_into_their_own_job_alone(
    tmp_path: Path,
) -> None:
    with slab_job(positions=POSITIONS) as job, slab_job(positions=POSITIONS) as other:
        failed = Failed(SECOND, 0.3, None, RefusedError("it diverged"))
        batch = langslice.Registrations([job.section(FIRST).placed_at(0.12)], [failed])
        saved = batch.save(tmp_path / "b.npz")
        assert not list(tmp_path.glob("*.part"))
        loaded = langslice.Registrations.load(saved, job)
        assert loaded[0].position_mm == 0.12 and loaded.failed[0].refusal.message == "it diverged"
        with refused(match="holds registrations of the job in"):
            langslice.Registrations.load(saved, other)
        cut = tmp_path / "cut.npz"
        cut.write_bytes(saved.read_bytes()[:64])
        with refused(match="not saved registrations"):
            langslice.Registrations.load(cut, job)
        with refused(match="registrations of another job's sections"):
            job.write([other.section(FIRST).placed_at(0.12)])
        with refused(match="call the engine once per job"):
            elastix([job.section(FIRST), other.section(FIRST)])
        with refused(match="call the engine once per job"):
            engines.spomialign([job.section(FIRST), other.section(FIRST)])
        for wrong in ([], FIRST, [FIRST], [job.section(FIRST), FIRST]):
            with refused(match="sections is a Section or a list"):
                engines.register(wrong, engines.ElastixAffineRegistration())


class Slow:
    """A method that holds each fit a moment on the thread it runs on and fails on the fixed
    image *failing*."""

    def __init__(self, parallel_fits: int, failing: np.ndarray) -> None:
        self.parallel_fits, self.failing, self.threads = parallel_fits, failing, set[int]()

    def register(self, fixed: Any, moving: Any, *, initial_transform: Any = None, **_: Any) -> Any:
        """The initial transform, after a moment."""
        self.threads.add(threading.get_ident())
        time.sleep(0.1)
        if np.array_equal(fixed.array, self.failing):
            raise RuntimeError("this one fails")
        return langslice.RegistrationResult(initial_transform, "slow")


def test_fits_run_together_keep_their_order() -> None:
    with slab_job(positions=POSITIONS) as job:
        failing = job.section(SECOND).image().array
        together, alone = Slow(4, failing), Slow(1, failing)
        made = [langslice.register(job.sections, method) for method in (together, alone)]
        assert len(together.threads) > 1 and len(alone.threads) == 1
        assert [held.id for held in made[0]] == [held.id for held in made[1]] == [FIRST, THIRD]
        assert [failed.section for failed in made[0].failed] == [SECOND]
        assert "this one fails" in made[0].failed[0].refusal.message
        assert not Path(job.folder, "logs", "partial").exists()
