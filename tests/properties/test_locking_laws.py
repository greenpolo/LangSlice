"""Two handles on one job folder, with threads: a read never waits for the other handle's write
block, threads writing different sections each land every write, and a result computed from a
section that changed meanwhile is refused stale with nothing written."""

from __future__ import annotations

import threading
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import numpy as np
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import langslice
from tests.slab_job import POSITIONS, counted_saves, moved_placement, registered, slab_job

SECTIONS = list(POSITIONS)
STALE = "changed while the fit ran"
WAIT_S = 20.0
FEW = settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))


@dataclass(frozen=True)
class Place:
    name: str
    position_mm: float


@dataclass(frozen=True)
class Turn:
    name: str
    rotate_deg: float


@dataclass(frozen=True)
class Damage:
    name: str
    marked: bool


Step = Place | Turn | Damage


def apply(job: Any, step: Step) -> None:
    match step:
        case Place(name, position_mm):
            assert job.write([job.section(name).placed_at(position_mm)]).ok
        case Turn(name, rotate_deg):
            section = job.section(name)
            moved = moved_placement(section, rotate_deg=rotate_deg)
            assert job.write([section.transform_from(moved)]).ok
        case Damage(name, marked):
            regions = ["root"] if marked else []
            assert job.mark_damage(section=name, regions=regions)["status"] == "ok"


def read_by_a_fit(job: Any, name: str) -> tuple[Any, ...]:
    section = job.section(name)
    return (
        section.position_mm,
        section.damaged_regions,
        np.asarray(section.fixed_to_moving).tobytes(),
    )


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
            for matrix in turns[name]:
                landed.append(handle.write([handle.section(name).transform_from(matrix)]).ok)

        threads = [
            threading.Thread(target=turn, args=(handle, name))
            for handle, name in zip(handles, SECTIONS, strict=True)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(WAIT_S)
        assert landed == [True] * 2 * len(SECTIONS)
        assert len(saves) == 2 * len(SECTIONS)
        for name in SECTIONS:
            assert np.allclose(job.section(name).fixed_to_moving, turns[name][-1][:2])


names = st.sampled_from(SECTIONS)
steps = st.one_of(
    st.builds(Place, names, st.sampled_from([0.6, 1.0, 1.21])),
    st.builds(Turn, names, st.sampled_from([0.0, 9.0])),
    st.builds(Damage, names, st.booleans()),
)


@FEW
@given(names, st.lists(steps, max_size=4))
@example(SECTIONS[0], [Damage(SECTIONS[0], True)])
@example(SECTIONS[0], [Damage(SECTIONS[1], True), Place(SECTIONS[2], 1.21)])
@example(SECTIONS[1], [Turn(SECTIONS[1], 9.0)])
@example(SECTIONS[2], [Place(SECTIONS[2], 1.21)])
def test_a_result_computed_from_a_changed_section_is_refused_stale(
    name: str, meanwhile: list[Step]
) -> None:
    """A fit's result is written exactly when its section still is what the fit read."""
    with (
        slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job,
        langslice.open_job(job.folder) as other,
    ):
        read_as, held = job.section(name).digest, read_by_a_fit(job, name)
        for step in meanwhile:
            apply(other, step)
        before, unchanged = registered(other), read_by_a_fit(other, name) == held
        section = job.section(name)
        fitted = section.transform_from(moved_placement(section, rotate_deg=1.0), digest=read_as)
        result = job.write([fitted])
        (row,) = result.rows
        if unchanged:
            assert row["status"] == "ok" and result.written == [name], row
            assert registered(job) != before
        else:
            assert row["status"] != "ok" and STALE in str(row["message"]), row
            assert result.written == [] and registered(job) == before
