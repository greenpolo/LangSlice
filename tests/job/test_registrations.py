"""A result not written yet is a registration carrying the digest of the section it was made
from; ``job.write`` lands a batch as one write, one row per registration, and refuses the ones
whose section changed meanwhile."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from langslice.core.refusal import RefusedError
from langslice.engines.registration import fit_each
from langslice.job.pictures import NOT_WRITTEN
from langslice.job.registration import AffineFit, Failed, Registration, Registrations
from langslice.job.section import Section
from langslice.job.writes import WriteResult
from tests.refusals import refused
from tests.slab_job import (
    POSITIONS,
    counted_saves,
    fit_affine,
    moved_placement,
    place_affine,
    slab_job,
)

FIRST, SECOND, THIRD = POSITIONS
TURNED = {"rotate_deg": 1.0, "shift_mm": (0.01, 0.03)}


def turned_of(section: Any, note: str = "") -> Registration:
    return section.transform_from(moved_placement(section, **TURNED), note=note)


@pytest.mark.slow
def test_one_write_lands_a_position_a_transform_and_a_deformation_as_one_step() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [FIRST])
        before = job.status().rows
        frame = job.section(FIRST)
        bent = frame.deformation_from(frame.native_xy(), note="as it stands", digest=frame.digest)
        turned = turned_of(job.section(SECOND), note="by hand")
        moved = job.section(THIRD).placed_at(0.23)
        assert bent.digest == frame.digest and bent.note == "as it stands"
        assert bent.summary["displacement_mm"]["max"] < 0.01 and turned.summary == {}
        assert np.allclose(turned.matrix, moved_placement(job.section(SECOND), **TURNED)[:2])
        assert isinstance(turned, AffineFit) and turned.transform.note == "by hand"
        assert (bent.kind, turned.kind) == ("field", "affine")
        assert job.status().rows == before
        with counted_saves() as saves:
            result = job.write([bent, turned, moved])
        assert len(saves) == 1 and result.ok and result.failed() == []
        assert [(row["id"], row["status"]) for row in result.rows] == [
            (FIRST, "ok"),
            (SECOND, "ok"),
            (THIRD, "ok"),
        ]
        assert result.rows[2]["position_mm"] == 0.23 and job.section(THIRD).position_mm == 0.23
        assert job.section(FIRST).deformation is not None
        held = job.section(SECOND).affine
        assert held is not None and held.kind == "script"


def test_a_registration_whose_section_changed_is_that_rows_refusal() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        early = job.section(SECOND).placed_at(0.17)
        assert job.write([job.section(SECOND).placed_at(0.16)]).written == [SECOND]
        result = job.write([early, job.section(THIRD).placed_at(0.23)])
        assert "changed while the fit ran" in _row(result, SECOND)["message"]
        assert result.written == [THIRD] and job.section(SECOND).position_mm == 0.16
        place_affine(job, list(POSITIONS))
        bent = {
            name: job.section(name).deformation_from(job.section(name).native_xy() + shift)
            for name, shift in ((FIRST, 0.5), (SECOND, 1.0), (THIRD, 1.5))
        }
        assert job.write([turned_of(job.section(SECOND))]).ok
        result = job.write(list(bent.values()))
        assert "changed while the fit ran" in _row(result, SECOND)["message"]
        assert result.written == [FIRST, THIRD] and not job.section(SECOND).deformation
        for name in (FIRST, THIRD):
            assert np.allclose(job.section(name).native_xy(), bent[name].map, atol=0.05)


def test_a_candidate_plane_is_written_with_its_registration() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        section = job.section(FIRST)
        before = section.angles
        here = turned_of(section)
        there = here.at(position_mm=0.17, angles=(4.0, 0.0))
        assert here.position_mm is None and there.position_mm == 0.17
        assert isinstance(here, AffineFit) and isinstance(there, AffineFit)
        assert there.transform == here.transform and not np.allclose(there.matrix, here.matrix)
        saved = job.pictures.show(there.picture())[0]
        assert NOT_WRITTEN in saved.caption and "angles" in saved.caption
        assert job.write([there]).ok
        now = job.section(FIRST)
        assert now.position_mm == pytest.approx(0.17) and now.angles == (4.0, 0.0)
        assert job.section(SECOND).angles == before
        with refused(match="s0.png's"):
            job.section(SECOND).overlay(there)


def test_the_stacks_angles_are_written_with_some_or_all_positions() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        before = {name: job.section(name).position_mm for name in POSITIONS}
        partial = job.write(
            [job.section(FIRST).placed_at(before[FIRST] + 0.05)], angles=(3.0, -2.0)
        )
        assert partial.ok and partial.details["angles"] == [3.0, -2.0]
        assert job.status().cutting_angles_deg == {"pitch": 3.0, "yaw": -2.0}
        assert job.section(FIRST).position_mm == pytest.approx(before[FIRST] + 0.05)
        assert job.section(SECOND).position_mm == pytest.approx(before[SECOND])
        assert {section.angles for section in job.sections} == {(3.0, -2.0)}
        with counted_saves() as saves, job.writing():
            everywhere = [job.section(name).placed_at(mm + 0.01) for name, mm in POSITIONS.items()]
            assert job.write(everywhere, angles=(0.0, 0.0)).ok
            assert job.write([turned_of(job.section(FIRST))]).ok
            assert saves == []
        assert len(saves) == 1


def test_failed_fits_and_what_is_not_a_registration_are_refused() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        failed = RefusedError("the fit diverged")
        batch = Registrations(
            [job.section(FIRST).placed_at(0.17)],
            [Failed(FIRST, 0.3, None, failed), Failed(SECOND, None, None, failed)],
        )
        result = job.write(batch)
        assert not result.ok and result.written == [FIRST]
        assert [(row["id"], row["status"]) for row in result.rows] == [
            (FIRST, "ok"),
            (SECOND, "error"),
        ]
        assert _row(result, SECOND)["message"] == "the fit diverged"
        with counted_saves() as saves:
            with refused(match="entry 1 is a ndarray"):
                job.write([job.section(THIRD).placed_at(0.27), np.eye(3)])
            with refused(match="entry 0 is a dict"):
                job.write([{"id": THIRD, "position_mm": 0.27}])
        assert saves == [] and job.section(THIRD).position_mm != 0.27
        with refused():
            job.section(FIRST).transform_from(np.zeros((2, 3)))
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        with refused(match="make it at a candidate plane"):
            section.deformation_from(section.native_xy()).at(position_mm=0.2)


def test_a_saved_deformation_loads_and_writes_as_it_was(tmp_path: Path) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        bent = section.deformation_from(section.native_xy() + 0.5, note="kept")
        failed = Failed(SECOND, 0.3, None, RefusedError("it diverged"))
        saved = Registrations([bent, section.placed_at(0.12)], [failed]).save(tmp_path / "b.npz")
        loaded = Registrations.load(saved, job)
        back, moved = loaded
        assert moved.position_mm == 0.12 and back.digest == bent.digest and back.note == "kept"
        assert back.summary["displacement_mm"] == pytest.approx(
            bent.summary["displacement_mm"], abs=1e-4
        )
        assert loaded.failed[0].refusal.message == "it diverged"
        assert job.write([back]).ok
        assert np.allclose(job.section(FIRST).native_xy(), bent.map, atol=0.05)
        cut = tmp_path / "cut.npz"
        cut.write_bytes(saved.read_bytes()[:64])
        with refused(match="not saved registrations"):
            Registrations.load(cut, job)


def test_fits_run_together_keep_their_order() -> None:
    with slab_job(positions=POSITIONS) as job:
        running, most = [0], [0]
        lock = threading.Lock()

        def fit(section: Section) -> Registration:
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.2)
            with lock:
                running[0] -= 1
            if section.id == SECOND:
                raise RefusedError("this one fails")
            return section.placed_at(0.1)

        together = fit_each(job.sections, fit, at_once=4, engine="test")
        alone = fit_each(job.sections, fit, engine="test")
        assert most[0] > 1
        assert [(p.id, p.position_mm) for p in together] == [(p.id, p.position_mm) for p in alone]
        assert [f.section for f in together.failed] == [SECOND]
        assert not Path(job.folder, "logs", "partial").exists()


def _row(result: WriteResult, name: str) -> dict[str, Any]:
    return next(row for row in result.rows if row["id"] == name)
