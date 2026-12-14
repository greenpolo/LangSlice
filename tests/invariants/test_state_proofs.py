"""Invariants of a job's state, checked against a model on drawn call orders.

Writes, undos, damage marks and a refused write are called on three sections
in drawn orders, with few distinct values so that states come back and writes
to one section interleave with writes to the others. A model that is a plain
dictionary of what each section holds, and what its registrations were, says
what ``state.json`` must hold after every call. Proof level: model checking
on drawn orders; the orders that matter are fixed as examples.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hypothesis import example, given, settings
from hypothesis import strategies as st

import langslice
from langslice.core.refusal import RefusalCode, RefusedError
from tests.synthetic_job import POSITIONS, synthetic_job

SECTIONS = list(POSITIONS)
OK = "ok"
TOLD_APART = ("made", "written_at", "created_at", "updated_at", "langslice")
PLACES = {"s0.png": (0.1, 0.12), "s1.png": (0.15, 0.17), "s2.png": (0.2, 0.22)}
TURNS = (0.0, 7.0, -12.0)
BEYOND_THE_ATLAS_DEG = 200.0
sections = st.sampled_from(SECTIONS)
calls = st.one_of(
    st.tuples(st.just("place"), sections, st.integers(0, 1)),
    st.tuples(st.just("turn"), sections, st.integers(0, len(TURNS) - 1)),
    st.tuples(st.just("damage"), sections, st.integers(0, 1)),
    st.tuples(st.just("undo"), sections, st.just(0)),
    st.tuples(st.just("refused"), sections, st.just(0)),
)
EXAMPLE_CALLS = [
    ("turn", "s0.png", 1),
    ("place", "s1.png", 1),
    ("turn", "s0.png", 2),
    ("undo", "s0.png", 0),
    ("undo", "s0.png", 0),
    ("damage", "s2.png", 1),
    ("refused", "s1.png", 0),
    ("turn", "s0.png", 1),
    ("place", "s1.png", 0),
    ("damage", "s2.png", 0),
    ("turn", "s0.png", 2),
    ("turn", "s1.png", 0),
    ("undo", "s2.png", 0),
]


class Model:
    """What each section holds, and the registrations it has held in the
    order they were first written, with the one it holds now."""

    def __init__(self) -> None:
        self.position = dict(POSITIONS)
        self.rotation: dict[str, float | None] = dict.fromkeys(SECTIONS)
        self.damaged = dict.fromkeys(SECTIONS, False)
        self.registrations: dict[str, list[float]] = {name: [] for name in SECTIONS}
        self.now: dict[str, int] = dict.fromkeys(SECTIONS, -1)

    def turn(self, name: str, degrees: float) -> None:
        held = self.registrations[name]
        if degrees not in held:
            held.append(degrees)
        self.now[name] = held.index(degrees)
        self.rotation[name] = degrees

    def can_undo(self, name: str) -> bool:
        return self.now[name] > 0

    def undo(self, name: str) -> None:
        self.now[name] -= 1
        self.rotation[name] = self.registrations[name][self.now[name]]

    def held(self) -> dict[str, tuple[float, float | None, bool]]:
        return {
            name: (self.position[name], self.rotation[name], self.damaged[name])
            for name in SECTIONS
        }


def read(job: Any, name: str) -> Any:
    return json.loads(Path(job.folder, name).read_text(encoding="utf-8"))


def undo_steps(job: Any) -> int:
    path = Path(job.folder, "history", "undo.json")
    return len(json.loads(path.read_text(encoding="utf-8"))["undo"]) if path.is_file() else 0


def held_on_disk(job: Any) -> dict[str, tuple[float, float | None, bool]]:
    rows = {row["id"]: row for row in read(job, "state.json")["slices"]}
    return {
        name: (
            rows[name]["position_mm"],
            rows[name]["transform"]["physical"]["rotation_deg"]
            if rows[name]["transform"]
            else None,
            bool(rows[name]["damaged_regions"]),
        )
        for name in SECTIONS
    }


def without_dates(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: without_dates(item) for key, item in value.items() if key not in TOLD_APART}
    if isinstance(value, list):
        return [without_dates(item) for item in value]
    return value


def derived(job: Any) -> str:
    return json.dumps(without_dates(read(job, "registration.json")["sections"]), sort_keys=True)


def all_states(job: Any) -> str:
    state = read(job, "state.json")
    return json.dumps(
        {"sections": state["slices"], "angles": state["cutting_angles_deg"]}, sort_keys=True
    )


@settings(max_examples=12, deadline=None)
@given(st.lists(calls, min_size=1, max_size=12))
@example(EXAMPLE_CALLS)
def test_each_write_and_the_derived_file_follow_the_model_on_every_order(
    walk: list[tuple[str, str, int]],
) -> None:
    """Invariants: after every call ``state.json`` holds what the model says
    (each section's position, in-plane turn and damage, and an undo going to
    the registration written before the current one); an accepted write is
    one undo step and a refused one, or an undo with nothing before it,
    changes nothing and is told its code (so does a damage mark that changes
    nothing); and ``registration.json`` is a function of the state: the same
    state always has the same derived file, which states that come back
    check."""
    model = Model()
    with synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        derived_of = {all_states(job): derived(job)}
        assert held_on_disk(job) == model.held()
        for kind, name, which in walk:
            steps, before = undo_steps(job), all_states(job)
            accepted = True
            if kind == "place":
                model.position[name] = PLACES[name][which]
                assert job.write([job.section(name).placed_at(PLACES[name][which])]).ok
            elif kind == "turn":
                model.turn(name, TURNS[which])
                moved = job.section(name).adjusted(rotate_deg=TURNS[which], start="identity")
                assert job.write([moved]).ok
            elif kind == "damage":
                accepted = bool(which) != model.damaged[name]
                model.damaged[name] = bool(which)
                marked = job.mark_damage(section=name, regions=["root"] if which else [], note="")
                assert marked["status"] == OK, marked
            elif kind == "undo":
                if model.can_undo(name):
                    model.undo(name)
                    assert job.section(name).undo().written == [name]
                else:
                    accepted = False
                    try:
                        job.section(name).undo()
                    except RefusedError as raised:
                        assert raised.code == RefusalCode.NOT_FOUND
                    else:
                        raise AssertionError("an undo with nothing before it was written")
            else:
                accepted = False
                refused = job.write(
                    [job.section(name).placed_at(PLACES[name][0])],
                    angles=(BEYOND_THE_ATLAS_DEG, 0.0),
                )
                assert not refused.ok and refused.error == RefusalCode.BAD_ARGUMENT
                assert refused.written == []
            assert held_on_disk(job) == model.held(), (kind, name, which)
            assert undo_steps(job) == steps + accepted, (kind, name, which)
            if not accepted:
                assert all_states(job) == before
            now = all_states(job)
            assert derived_of.setdefault(now, derived(job)) == derived(job), (kind, name, which)
        folder, rows = job.folder, job.status()["rows"]
        with langslice.open_job(folder) as again:
            assert again.status()["rows"] == rows
            assert held_on_disk(again) == model.held()
