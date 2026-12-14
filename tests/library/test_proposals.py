"""A result that is not written yet is one type, the proposal, and one write
lands it.

A section makes its proposals (a position, a transform, a deformation); each
carries the digest of the section it was computed from. ``job.write`` writes
them as one undo step, refuses the ones whose section changed meanwhile and
answers one row per proposal.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, Refused
from langslice.library.pictures import NOT_WRITTEN
from tests.refusals import refused
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

FIRST, SECOND, THIRD = POSITIONS
TURNED = [1.0, 0.02, 0.01, -0.02, 1.0, 0.03]


def registered(job: object) -> object:
    return job.status()["rows"]


def undo_steps(job: object) -> int:
    """How many undo steps the job folder holds."""
    path = Path(job.folder, "history", "undo.json")
    return len(json.loads(path.read_text(encoding="utf-8"))["undo"]) if path.is_file() else 0


@pytest.mark.slow
def test_one_write_lands_a_position_a_transform_and_a_deformation_as_one_step() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [FIRST])
        before = registered(job)
        frame = job.section(FIRST).frame()
        bent = job.section(FIRST).deformation_from(
            frame.native_xy(), note="as it stands", digest=frame.digest
        )
        turned = job.section(SECOND).transform_from(params=TURNED, note="by hand")
        moved = job.section(THIRD).placed_at(0.23)
        assert (bent.id, turned.id, moved.id) == (FIRST, SECOND, THIRD)
        assert bent.digest == frame.digest and bent.note == "as it stands"
        assert np.allclose(bent.map, frame.native_xy())
        assert bent.summary["displacement_mm"]["max"] < 0.01 and turned.summary == {}
        assert bent.inverse_consistency_mm and turned.inverse_consistency_mm == {}
        assert turned.transform is not None and turned.transform.params == tuple(TURNED)
        assert turned.transform.note == "by hand" and turned.deformation is None
        assert bent.deformation is not None and bent.transform is None
        assert bent.deformation["steps"][0]["note"] == "as it stands"
        assert moved.position_mm == 0.23
        assert registered(job) == before

        steps = undo_steps(job)
        result = job.write([bent, turned, moved])
        assert result.ok and [row["status"] for row in result.rows] == ["ok"] * 3
        assert [row["id"] for row in result.rows] == [FIRST, SECOND, THIRD]
        assert set(result.written) == {FIRST, SECOND, THIRD}
        assert result.rows[0]["displacement_mm"] == bent.summary["displacement_mm"]
        assert result.rows[2]["position_mm"] == 0.23
        assert job.section(THIRD).position_mm == 0.23
        assert job.section(FIRST).deformation is not None
        held = job.section(SECOND).affine
        assert held is not None and held.kind == "script" and held.params == tuple(TURNED)
        assert undo_steps(job) == steps + 1


def test_a_proposal_whose_section_changed_is_that_rows_refusal() -> None:
    with synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        early = job.section(SECOND).placed_at(0.17)
        other = job.section(THIRD).placed_at(0.23)
        moved = job.write([job.section(SECOND).placed_at(0.16)])
        assert moved.written == [SECOND], moved
        result = job.write([early, other])
        stale, landed = result.rows
        assert stale["id"] == SECOND and stale["error"] == RefusalCode.STALE_INPUT
        assert landed["status"] == "ok" and result.written == [THIRD]
        assert job.section(SECOND).position_mm == 0.16
        assert result.refusal(SECOND).code == RefusalCode.STALE_INPUT


def test_a_frozen_property_is_that_rows_refusal() -> None:
    with synthetic_job(
        positions=POSITIONS, tasks=["position", "transform"], frozen={SECOND: ["position"]}
    ) as job:
        result = job.write(
            [job.section(SECOND).placed_at(0.17), job.section(THIRD).placed_at(0.23)]
        )
        assert [row.get("error") for row in result.rows] == [RefusalCode.FROZEN, None]
        assert result.written == [THIRD]


def test_a_candidate_plane_is_written_with_its_proposal() -> None:
    with synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        section = job.section(FIRST)
        here = section.transform_from(params=TURNED)
        there = here.at(position_mm=0.17, angles=(4.0, 0.0))
        assert there.position_mm is None and there.at_position_mm == 0.17
        assert there.at_angles == (4.0, 0.0) and there.transform == here.transform
        assert not np.allclose(there.matrix, here.matrix)
        saved = job.pictures.show(there.picture())[0]
        assert NOT_WRITTEN in saved.caption and "angles" in saved.caption
        assert job.write([there]).ok
        now = job.section(FIRST)
        assert now.position_mm == pytest.approx(0.17) and now.angles == (4.0, 0.0)
        assert job.section(SECOND).angles == section.angles
        with refused(RefusalCode.BAD_ARGUMENT, match="s0.png's"):
            job.section(SECOND).overlay(there)


def test_the_stacks_angles_are_written_for_every_section_or_not_at_all() -> None:
    with synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        before = registered(job)
        partial = job.write([job.section(SECOND).placed_at(0.17)], angles=(3.0, -2.0))
        assert not partial.ok and partial.error == RefusalCode.BAD_ARGUMENT
        assert registered(job) == before
        tilted = job.write([], angles=(3.0, -2.0))
        assert tilted.ok and tilted.details["angles"] == [3.0, -2.0]
        assert {section.angles for section in job.sections} == {(3.0, -2.0)}
        steps = undo_steps(job)
        with job.writing():
            everywhere = [job.section(name).placed_at(mm + 0.01) for name, mm in POSITIONS.items()]
            assert job.write(everywhere, angles=(0.0, 0.0)).ok
            assert job.write([job.section(FIRST).transform_from(params=TURNED)]).ok
        assert undo_steps(job) == steps + 1


@pytest.mark.slow
def test_a_proposal_of_ones_own_refuses_what_it_cannot_hold() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(FIRST)
        with refused(RefusalCode.BAD_ARGUMENT, match="matrix"):
            section.transform_from()
        fit_affine(job, [FIRST])
        frame = job.section(FIRST).frame()
        with refused(RefusalCode.BAD_ARGUMENT, match="make it at a candidate plane"):
            section.deformation_from(frame.native_xy()).at(position_mm=0.2)


@pytest.mark.slow
def test_a_proposal_gives_back_the_facts_recorded_with_its_deformation() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [FIRST])
        section = job.section(FIRST)
        flat = section.frame().native_xy()
        facts = {"off_plane_um": {"median": 12.5, "max": 40.0}, "own_angles": [1.0, -2.0]}
        assert section.deformation_from(flat, meta=facts).meta == facts
        assert section.deformation_from(flat).meta == {}
        assert section.placed_at(0.12).meta == {}


def test_fits_run_together_keep_their_order_and_each_candidate_is_kept_once() -> None:
    import threading
    import time

    from langslice.engines._shared.candidates import fit_each
    from langslice.library.proposals import Proposals

    with synthetic_job(positions=POSITIONS) as job:
        sections = job.sections
        running, most = [0], [0]
        lock = threading.Lock()

        def fit(section: object, position: float | None, _angles: object) -> object:
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.2)
            with lock:
                running[0] -= 1
            if section.id == SECOND and position == 0.2:
                raise Refused(RefusalCode.BAD_ARGUMENT, "this one fails")
            return section.placed_at(position)

        planes = [(0.1, None), (0.2, None)]
        together = fit_each(sections, planes, fit, at_once=4)
        alone = fit_each(sections, planes, fit)
        assert most[0] > 1
        assert [(p.id, p.position_mm) for p in together.items] == [
            (p.id, p.position_mm) for p in alone.items
        ]
        assert [f.section for f in together.failed] == [SECOND]
        partial = Path(job.folder, "logs", "partial")
        folders = sorted(path for path in partial.iterdir() if path.is_dir())
        assert len(folders) >= 1 and len(list(folders[-1].glob("*.pkl"))) == 2 * len(sections)
        kept = Proposals.load(folders[-1], job)
        assert len(kept.items) == len(alone.items) and len(kept.failed) == 1
