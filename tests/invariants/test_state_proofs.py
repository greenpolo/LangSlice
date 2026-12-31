"""Invariants of a job's state, checked against a model on drawn call orders.

Writes, damage marks and a refused write are called on three sections in
drawn orders, with few distinct values so that states come back and writes
to one section interleave with writes to the others. A model that is a plain
dictionary of what each section holds says what the state files must hold
after every call. Proof level: model checking
on drawn orders; the orders that matter are fixed as examples.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hypothesis import example, given, settings
from hypothesis import strategies as st

import langslice
from langslice.core.refusal import RefusalCode
from tests.placing import adjusted
from tests.refusals import refused
from tests.slab_job import POSITIONS, counted_saves, slab_job, state_json

SECTIONS = list(POSITIONS)
OK = "ok"
TOLD_APART = ("made", "written_at", "created_at", "updated_at", "langslice")
PLACES = {"s0.png": (0.6, 0.62), "s1.png": (1.0, 1.02), "s2.png": (1.4, 1.42)}
TURNS = (0.0, 7.0, -12.0)
sections = st.sampled_from(SECTIONS)
calls = st.one_of(
    st.tuples(st.just("place"), sections, st.integers(0, 1)),
    st.tuples(st.just("turn"), sections, st.integers(0, len(TURNS) - 1)),
    st.tuples(st.just("damage"), sections, st.integers(0, 1)),
    st.tuples(st.just("refused"), sections, st.just(0)),
)
EXAMPLE_CALLS = [
    ("turn", "s0.png", 1),
    ("place", "s1.png", 1),
    ("turn", "s0.png", 2),
    ("turn", "s0.png", 1),
    ("damage", "s2.png", 1),
    ("refused", "s1.png", 0),
    ("turn", "s0.png", 1),
    ("place", "s1.png", 0),
    ("damage", "s2.png", 0),
    ("turn", "s0.png", 2),
    ("turn", "s1.png", 0),
]


class Model:
    """What each section holds."""

    def __init__(self) -> None:
        self.position = dict(POSITIONS)
        self.rotation: dict[str, float | None] = dict.fromkeys(SECTIONS)
        self.damaged = dict.fromkeys(SECTIONS, False)

    def held(self) -> dict[str, tuple[float, float | None, bool]]:
        return {
            name: (self.position[name], self.rotation[name], self.damaged[name])
            for name in SECTIONS
        }


def read(job: Any, name: str) -> Any:
    return json.loads(Path(job.folder, name).read_text(encoding="utf-8"))


def held_on_disk(job: Any) -> dict[str, tuple[float, float | None, bool]]:
    rows = {row["id"]: row for row in state_json(job.folder)["slices"]}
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
    job.export("registration")
    return json.dumps(without_dates(read(job, "registration.json")["sections"]), sort_keys=True)


def all_states(job: Any) -> str:
    state = state_json(job.folder)
    return json.dumps(
        {"sections": state["slices"], "angles": state["cutting_angles_deg"]}, sort_keys=True
    )


@settings(max_examples=12, deadline=None)
@given(st.lists(calls, min_size=1, max_size=12))
@example(EXAMPLE_CALLS)
def test_each_write_and_the_derived_file_follow_the_model_on_every_order(
    walk: list[tuple[str, str, int]],
) -> None:
    """Invariants: after every call the state files hold what the model says
    (each section's position, in-plane turn and damage); a write that changes a
    section saves the state once, and a refused one changes nothing, saves
    nothing and is told its code (so does a damage mark that changes nothing);
    and ``registration.json`` is a function of the state: the same state always
    exports the same file, which states that come back check."""
    model = Model()
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        derived_of = {all_states(job): derived(job)}
        assert held_on_disk(job) == model.held()
        for kind, name, which in walk:
            before = all_states(job)
            accepted = True
            with counted_saves() as saves:
                if kind == "place":
                    model.position[name] = PLACES[name][which]
                    assert job.write([job.section(name).placed_at(PLACES[name][which])]).ok
                elif kind == "turn":
                    model.rotation[name] = TURNS[which]
                    moved = adjusted(
                        job.section(name), rotate_deg=TURNS[which], initial_transform="identity"
                    )
                    assert job.write([moved]).ok
                elif kind == "damage":
                    accepted = bool(which) != model.damaged[name]
                    model.damaged[name] = bool(which)
                    marked = job.mark_damage(
                        section=name, regions=["root"] if which else [], note=""
                    )
                    assert marked["status"] == OK, marked
                else:
                    accepted = False
                    with refused(RefusalCode.BAD_ARGUMENT):
                        job.write(
                            [job.section(name).placed_at(PLACES[name][0])],
                            angles=(float("nan"), 0.0),
                        )
            assert held_on_disk(job) == model.held(), (kind, name, which)
            now = all_states(job)
            assert len(saves) == (1 if accepted else 0), (kind, name, which, saves)
            if not accepted:
                assert now == before
            assert derived_of.setdefault(now, derived(job)) == derived(job), (kind, name, which)
        folder, rows = job.folder, job.status()["rows"]
        with langslice.open_job(folder) as again:
            assert again.status()["rows"] == rows
            assert held_on_disk(again) == model.held()
