"""Invariants of a job's state, checked on every short order of calls.

Two writes, undo and redo are called in an order that holds every sequence
of four of them once (a de Bruijn sequence, 259 calls on one job), against a
model that is a list of registrations and a place in it. Proof level:
bounded model checking, every order of calls up to length four from the
states the walk reaches; longer orders are not covered.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import langslice
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS, write_sections

SECTIONS = list(POSITIONS)
OK = "ok"
CALLS = ("place", "turn", "undo", "redo")
ORDER = 4
TOLD_APART = ("made", "written_at", "created_at", "updated_at", "langslice")


@contextmanager
def synthetic_job() -> Iterator[Any]:
    """A job on three synthetic sections in a folder of its own."""
    import langslice.toolbox.jobs as jobs
    from tests.deformable_synthetic import SyntheticAtlas

    atlas = SyntheticAtlas()
    make_context = jobs.context

    def context_on_synthetic_atlas(*args: object, **more: object) -> object:
        more["atlas_loader"] = lambda _name: atlas
        return make_context(*args, **more)

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        mock.patch.object(jobs, "context", context_on_synthetic_atlas),
        mock.patch.dict("os.environ", {"HOME": root, "USERPROFILE": root}),
    ):
        folder = Path(root) / "stack"
        write_sections(folder)
        with langslice.create_job(
            folder,
            positions=POSITIONS,
            pixel_size_um=PIXEL_SIZE_UM,
            preprocess="none",
            tasks=["position", "transform"],
        ) as job:
            yield job


def every_order_once(letters: int, length: int) -> list[int]:
    """A de Bruijn sequence: every word of *length* over *letters* letters
    appears once in it, read around."""
    word = [0] * letters * length
    out: list[int] = []

    def extend(at: int, period: int) -> None:
        if at > length:
            if length % period == 0:
                out.extend(word[1 : period + 1])
            return
        word[at] = word[at - period]
        extend(at + 1, period)
        for letter in range(word[at - period] + 1, letters):
            word[at] = letter
            extend(at + 1, at)

    extend(1, 1)
    return out + out[: length - 1]


def without_dates(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: without_dates(item) for key, item in value.items() if key not in TOLD_APART}
    if isinstance(value, list):
        return [without_dates(item) for item in value]
    return value


def read(job: Any, name: str) -> Any:
    return json.loads(Path(job.folder, name).read_text(encoding="utf-8"))


def registered(job: Any) -> str:
    state = read(job, "state.json")
    kept = {"sections": state["slices"], "angles": state["cutting_angles_deg"]}
    return json.dumps(kept, sort_keys=True)


def derived(job: Any) -> str:
    return json.dumps(without_dates(read(job, "registration.json")["sections"]), sort_keys=True)


def test_the_sequence_holds_every_order_of_four_calls() -> None:
    """The walk below is exhaustive: all 256 orders are in it."""
    walk = every_order_once(len(CALLS), ORDER)
    seen = {tuple(walk[at : at + ORDER]) for at in range(len(walk) - ORDER + 1)}
    assert len(seen) == len(CALLS) ** ORDER


def test_undo_redo_and_the_derived_file_follow_the_model_on_every_order() -> None:
    """Invariants: a write that changes the registration is exactly one undo
    step; undo and redo move one step and are refused at the ends; a write
    forgets what was undone; ``state.json`` on disk is the registration
    after every call; and ``registration.json`` is a function of the state
    (the same state always has the same derived file)."""
    with synthetic_job() as job:
        past = [registered(job)]
        ahead: list[str] = []
        derived_of = {past[0]: derived(job)}
        writes = 0
        for call in every_order_once(len(CALLS), ORDER):
            name = CALLS[call]
            if name == "undo":
                reply = job.undo()
                assert (reply["status"] == OK) is (len(past) > 1), reply
                if len(past) > 1:
                    ahead.append(past.pop())
            elif name == "redo":
                reply = job.redo()
                assert (reply["status"] == OK) is bool(ahead), reply
                if ahead:
                    past.append(ahead.pop())
            else:
                writes += 1
                if name == "place":
                    place = round(0.05 + 0.001 * (writes % 97), 3)
                    reply = job.position_sections(
                        sections=[{"id": SECTIONS[0], "position_mm": place}], view=False
                    )
                else:
                    turn = round(0.25 * (writes % 113) - 14.0, 2)
                    reply = job.interactive_transform(
                        sections=[{"id": SECTIONS[1], "rotation_deg": turn}], view=False
                    )
                assert reply["status"] == OK, reply
                now = registered(job)
                assert now != past[-1], (name, writes)
                past.append(now)
                ahead.clear()
            now = registered(job)
            assert now == past[-1], name
            assert derived_of.setdefault(now, derived(job)) == derived(job), name
        folder = job.folder
        rows = job.status()["rows"]
        with langslice.open_job(folder) as again:
            assert again.status()["rows"] == rows
