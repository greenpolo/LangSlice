"""Laws of a job folder: every property is the agent's to write whatever the tasks; two handles
and threads on one folder each land their writes, and a result computed from a section changed
meanwhile is refused stale; an identity deformation moves no point; a review comment's number is
never handed out twice."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import langslice
from langslice.job import review
from langslice.job.folder.layout import JobLayout
from langslice.job.stack_files import stored_stack
from tests.slab_job import POSITIONS, counted_saves, moved_placement, registered, slab_job

SECTIONS = list(POSITIONS)
WAIT_S = 20.0
VOXEL_UM = 50.0


def written(result: Any) -> bool:
    return result.ok and all(row["status"] == "ok" for row in result.rows)


def place(job: Any, name: str) -> bool:
    return written(job.write([job.section(name).placed_at(1.21)]))


def tilt(job: Any, _name: str) -> bool:
    return written(job.write([], angles=(2.0, 1.0)))


def turn(job: Any, name: str) -> bool:
    section = job.section(name)
    return written(job.write([section.transform_from(moved_placement(section, rotate_deg=9.0))]))


def damage(job: Any, name: str) -> bool:
    return bool(job.mark_damage(section=name, regions=["root"]).written)


@pytest.mark.parametrize("tasks", [["position"], ["nonlinear"]])
def test_every_property_is_written_whatever_the_tasks(tasks: list[str]) -> None:
    """Restrictions are instructions: a write the tasks do not ask for still goes through."""
    with slab_job(positions=POSITIONS, tasks=tasks) as job:
        for write in (place, tilt, turn, damage):
            before = registered(job)
            assert write(job, SECTIONS[1]), write
            assert registered(job) != before


def test_threads_writing_different_sections_each_land_every_write() -> None:
    with ExitStack() as opened:
        job = opened.enter_context(slab_job(positions=POSITIONS))
        handles = [job, opened.enter_context(langslice.open_job(job.folder)), job]
        turns = {
            name: [moved_placement(job.section(name), rotate_deg=d) for d in (4.0, -9.0)]
            for name in SECTIONS
        }
        saves = opened.enter_context(counted_saves())
        go = threading.Barrier(len(SECTIONS))
        landed: list[bool] = []

        def write_turns(handle: Any, name: str) -> None:
            go.wait(WAIT_S)
            landed.extend(
                handle.write([handle.section(name).transform_from(matrix)]).ok
                for matrix in turns[name]
            )

        threads = [
            threading.Thread(target=write_turns, args=pair)
            for pair in zip(handles, SECTIONS, strict=True)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(WAIT_S)
        assert landed == [True] * 2 * len(SECTIONS) and len(saves) == 2 * len(SECTIONS)
        for name in SECTIONS:
            assert np.allclose(job.section(name).fixed_to_moving, turns[name][-1][:2])


@pytest.mark.parametrize(
    ("meanwhile", "on_it"),
    [(damage, True), (turn, True), (place, True), (damage, False), (place, False)],
    ids=["damage", "turn", "place", "other-damage", "other-place"],
)
def test_a_result_computed_from_a_changed_section_is_refused_stale(
    meanwhile: Callable[[Any, str], bool], on_it: bool
) -> None:
    """A fit's result is written exactly when its section still is what the fit read."""
    name = SECTIONS[1]
    with (
        slab_job(positions=POSITIONS) as job,
        langslice.open_job(job.folder) as other,
    ):
        read_as = job.section(name).digest
        assert meanwhile(other, name if on_it else SECTIONS[2])
        before = registered(other)
        section = job.section(name)
        fitted = section.transform_from(moved_placement(section, rotate_deg=1.0), digest=read_as)
        result = job.write([fitted])
        (row,) = result.rows
        if on_it:
            assert row["status"] != "ok" and "changed while the fit ran" in str(row["message"])
            assert result.written == [] and registered(job) == before
        else:
            assert row["status"] == "ok" and result.written == [name], row
            assert registered(job) != before


@pytest.mark.parametrize("flip", [1.0, -1.0], ids=["upright", "mirrored"])
def test_an_identity_deformation_moves_no_point(flip: float) -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        start = job.section(SECTIONS[0])
        moved = moved_placement(start, rotate_deg=17.0, scale=(flip * 1.1, 0.9))
        assert written(job.write([start.transform_from(moved)]))
        before = np.asarray(job.section_maps(start.id).coords, dtype=float)
        still = job.section(start.id).native_xy(warp="linear").astype(np.float32)
        assert written(job.write([job.section(start.id).deformation_from(still)]))
        after = np.asarray(job.section_maps(start.id).coords, dtype=float)
    both = np.isfinite(before) & np.isfinite(after)
    assert both.mean() > 0.2
    assert float(np.abs(before[both] - after[both]).max()) < 0.1 * VOXEL_UM


@settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.lists(st.booleans(), min_size=1, max_size=30))
def test_a_review_comments_number_is_never_handed_out_twice(adds: list[bool]) -> None:
    with slab_job(positions=POSITIONS) as job:
        layout = JobLayout(Path(job.folder))
        stack = stored_stack(layout.folder)
        assert stack is not None
        given_out: list[int] = []
        for add in adds:
            held = [comment.id for comment in review.read_comments(layout)]
            if add or not held:
                made = review.add_comment(layout, stack, SECTIONS[0], [0, 0, 1, 1], "x")
                given_out.append(int(made.id))
            else:
                assert review.remove_comment(layout, held[len(held) // 2])
    assert given_out == sorted(set(given_out))
