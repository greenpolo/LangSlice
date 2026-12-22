"""A result that is not written yet is one type, the proposal, and one write
lands it.

A section makes its proposals (a position, a transform, a deformation); each
carries the digest of the section it was computed from. ``job.write`` writes
them as one write, refuses the ones whose section changed meanwhile and
answers one row per proposal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.pictures import NOT_WRITTEN
from langslice.job.proposals import Failed, Proposals
from tests.refusals import refused
from tests.slab_job import POSITIONS, fit_affine, place_affine, slab_job, write_numbers

FIRST, SECOND, THIRD = POSITIONS
TURNED = [1.0, 0.02, 0.01, -0.02, 1.0, 0.03]


def registered(job: object) -> object:
    return job.status()["rows"]


@pytest.mark.slow
def test_one_write_lands_a_position_a_transform_and_a_deformation_as_one_step() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [FIRST])
        before = registered(job)
        frame = job.section(FIRST)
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
        assert bent.deformation.steps[0]["note"] == "as it stands"
        assert moved.position_mm == 0.23
        assert registered(job) == before

        steps = len(write_numbers(job))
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
        assert len(write_numbers(job)) == steps + 1


def test_a_proposal_whose_section_changed_is_that_rows_refusal() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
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


def test_deformations_written_together_each_land_or_say_why_not() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, list(POSITIONS))
        bent = {
            name: job.section(name).deformation_from(job.section(name).native_xy() + shift)
            for name, shift in ((FIRST, 0.5), (SECOND, 1.0), (THIRD, 1.5))
        }
        turned = job.section(SECOND).transform_from(params=TURNED)
        assert job.write([turned]).ok
        result = job.write([bent[FIRST], bent[SECOND], bent[THIRD]])
        assert [row["id"] for row in result.rows] == [FIRST, SECOND, THIRD]
        assert result.refusal(SECOND).code == RefusalCode.STALE_INPUT
        assert result.written == [FIRST, THIRD] and not job.section(SECOND).deformation
        for name in (FIRST, THIRD):
            assert np.allclose(job.section(name).native_xy(), bent[name].map, atol=0.05)


def test_a_candidate_plane_is_written_with_its_proposal() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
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


def test_the_stacks_angles_are_written_with_some_or_all_positions() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        before = registered(job)
        partial = job.write([job.section(SECOND).placed_at(0.17)], angles=(3.0, -2.0))
        assert partial.ok and partial.details["angles"] == [3.0, -2.0]
        assert registered(job) != before
        tilted = job.write([], angles=(3.0, -2.0))
        assert tilted.ok and tilted.details["angles"] == [3.0, -2.0]
        assert {section.angles for section in job.sections} == {(3.0, -2.0)}
        steps = len(write_numbers(job))
        with job.writing():
            everywhere = [job.section(name).placed_at(mm + 0.01) for name, mm in POSITIONS.items()]
            assert job.write(everywhere, angles=(0.0, 0.0)).ok
            assert job.write([job.section(FIRST).transform_from(params=TURNED)]).ok
        assert len(write_numbers(job)) == steps + 1


def test_a_batch_whose_fits_failed_writes_a_row_for_each_section_left_without_one() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        failed = RefusedError(RefusalCode.FIT_FAILED, "the fit diverged")
        batch = Proposals(
            (job.section(FIRST).placed_at(0.17),),
            (
                Failed(FIRST, 0.3, None, failed),
                Failed(SECOND, None, None, failed),
                Failed(SECOND, 0.3, None, failed),
            ),
        )
        result = job.write(batch)
        assert not result.ok and result.written == [FIRST]
        assert [(row["id"], row["status"]) for row in result.rows] == [
            (FIRST, "ok"),
            (SECOND, "error"),
        ]
        assert result.refusal(SECOND).code == RefusalCode.FIT_FAILED
        nothing = job.write(Proposals((), (Failed(THIRD, None, None, failed),)))
        assert not nothing.ok and nothing.written == []


def test_a_write_of_something_that_is_not_a_proposal_is_refused_whole() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        steps = len(write_numbers(job))
        with refused(RefusalCode.BAD_ARGUMENT, match="entry 1 is a ndarray"):
            job.write([job.section(FIRST).placed_at(0.17), np.eye(3)])
        with refused(RefusalCode.BAD_ARGUMENT, match="entry 0 is a dict"):
            job.write([{"id": FIRST, "position_mm": 0.17}])
        assert len(write_numbers(job)) == steps and job.section(FIRST).position_mm != 0.17


def test_a_proposal_of_ones_own_refuses_what_it_cannot_hold() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(FIRST)
        with refused(RefusalCode.BAD_ARGUMENT, match="matrix"):
            section.transform_from()
        place_affine(job, [FIRST])
        frame = job.section(FIRST)
        with refused(RefusalCode.BAD_ARGUMENT, match="make it at a candidate plane"):
            section.deformation_from(frame.native_xy()).at(position_mm=0.2)


def test_a_saved_deformation_loads_with_its_arrays_as_they_were(tmp_path: Path) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        bent = section.deformation_from(section.native_xy() + 0.5)
        saved = Proposals((bent, section.placed_at(0.12))).save(tmp_path / "bent.pkl")
        back, moved = Proposals.load(saved, job)
        assert moved.position_mm == 0.12 and back.digest == bent.digest
        assert back.map.dtype == bent.map.dtype and np.array_equal(back.map, bent.map)
        assert back.map.flags.writeable
        kept, made = back.stored.warp, bent.stored.warp
        assert kept is not None and made is not None
        for name in ("field_mm", "inverse_field_mm", "labels", "footprint"):
            read, held = getattr(kept.record, name), getattr(made.record, name)
            assert read.dtype == held.dtype and np.array_equal(read, held), name
        assert back.summary == bent.summary
        assert job.write([back]).ok
        cut = tmp_path / "cut.pkl"
        cut.write_bytes(saved.read_bytes()[:64])
        with refused(RefusalCode.BAD_ARGUMENT, match="cut short"):
            Proposals.load(cut, job)


def test_a_proposal_gives_back_the_facts_recorded_with_its_deformation() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        flat = section.native_xy()
        facts = {"off_plane_um": {"median": 12.5, "max": 40.0}, "own_angles": [1.0, -2.0]}
        assert section.deformation_from(flat, meta=facts).meta == facts
        assert section.deformation_from(flat).meta == {}
        assert section.placed_at(0.12).meta == {}


def test_fits_run_together_keep_their_order_and_each_candidate_is_kept_once() -> None:
    import threading
    import time

    from langslice.engines.candidates import fit_each
    from langslice.job.proposals import Proposals

    with slab_job(positions=POSITIONS) as job:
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
                raise RefusedError(RefusalCode.BAD_ARGUMENT, "this one fails")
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


def test_cutting_angles_with_one_sections_position_leave_the_others_where_they_were() -> None:
    """Pairs round 4: angles written with one section's position move that section alone."""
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


def test_a_call_over_candidates_lets_old_partial_folders_go_past_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses
    import os
    import time

    from langslice.engines import candidates
    from langslice.engines.candidates import fit_each

    with slab_job(positions=POSITIONS) as job:
        partial = Path(job.folder, "logs", "partial")
        hour = 3600.0
        ages = {"oldest": 30 * hour, "older": 20 * hour, "old": 10 * hour, "running": 0.5 * hour}
        for name, age in ages.items():
            folder = partial / name
            folder.mkdir(parents=True)
            kept = folder / "00000.pkl"
            kept.write_bytes(b"x" * 1000)
            moment = time.time() - age
            os.utime(kept, (moment, moment))
        monkeypatch.setattr(
            candidates, "KEPT", dataclasses.replace(candidates.KEPT, most_bytes=2500)
        )
        fit_each(job.sections, [(0.1, None)], lambda s, p, _a: s.placed_at(p))
        left = {path.name for path in partial.iterdir()}
        assert {"running", "old"} <= left
        assert not {"older", "oldest"} & left
        assert len(left - set(ages)) == 1
