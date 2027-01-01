"""Two handles on one job folder, with threads: a read never waits for the other handle's write
block, threads writing different sections each land every write, and a result computed from a
section another handle changed meanwhile is refused stale with nothing written."""

from __future__ import annotations

import threading
from contextlib import ExitStack
from typing import Any

import numpy as np
import pytest

import langslice
from tests.slab_job import POSITIONS, counted_saves, moved_placement, registered, slab_job

SECTIONS = list(POSITIONS)
WAIT_S = 20.0


def test_a_read_answers_while_another_handle_is_in_its_write_block() -> None:
    with (
        slab_job(positions=POSITIONS, tasks=["position", "transform"]) as first,
        langslice.open_job(first.folder) as second,
    ):
        name = SECTIONS[1]
        saved_mm = second.section(name).position_mm
        seen: list[float] = []
        with first.writing():
            assert first.write([first.section(name).placed_at(saved_mm + 0.05)]).ok
            reader = threading.Thread(target=lambda: seen.append(second.section(name).position_mm))
            reader.start()
            reader.join(WAIT_S)
        assert seen == [saved_mm]
        assert second.section(name).position_mm == saved_mm + 0.05


def test_threads_writing_different_sections_each_land_every_write() -> None:
    with ExitStack() as opened:
        job = opened.enter_context(slab_job(positions=POSITIONS, tasks=["position", "transform"]))
        handles = [job, opened.enter_context(langslice.open_job(job.folder)), job]
        turns = {
            name: [moved_placement(job.section(name), rotate_deg=d) for d in (4.0, -9.0)]
            for name in SECTIONS
        }
        saves = opened.enter_context(counted_saves())
        go = threading.Barrier(len(SECTIONS))
        landed: list[bool] = []

        def turn(handle: Any, name: str) -> None:
            go.wait(WAIT_S)
            landed.extend(
                handle.write([handle.section(name).transform_from(matrix)]).ok
                for matrix in turns[name]
            )

        threads = [
            threading.Thread(target=turn, args=pair) for pair in zip(handles, SECTIONS, strict=True)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(WAIT_S)
        assert landed == [True] * 2 * len(SECTIONS) and len(saves) == 2 * len(SECTIONS)
        for name in SECTIONS:
            assert np.allclose(job.section(name).fixed_to_moving, turns[name][-1][:2])


def _place(job: Any, name: str) -> None:
    assert job.write([job.section(name).placed_at(1.21)]).ok


def _turn(job: Any, name: str) -> None:
    section = job.section(name)
    assert job.write([section.transform_from(moved_placement(section, rotate_deg=9.0))]).ok


def _damage(job: Any, name: str) -> None:
    job.mark_damage(section=name, regions=["root"])


@pytest.mark.parametrize(
    ("meanwhile", "on_it"),
    [(_damage, True), (_turn, True), (_place, True), (_damage, False), (_place, False)],
    ids=["damage", "turn", "place", "other-damage", "other-place"],
)
def test_a_result_computed_from_a_changed_section_is_refused_stale(
    meanwhile: Any, on_it: bool
) -> None:
    """A fit's result is written exactly when its section still is what the fit read."""
    name = SECTIONS[1]
    with (
        slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job,
        langslice.open_job(job.folder) as other,
    ):
        read_as = job.section(name).digest
        meanwhile(other, name if on_it else SECTIONS[2])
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
