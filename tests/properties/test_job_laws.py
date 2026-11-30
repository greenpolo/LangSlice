"""The laws of a job folder that past fixes restored, on generated call orders.

Each test opens the small synthetic brain and names the fix whose bug it
would have caught.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import langslice
from langslice.job import review
from langslice.job.folder.layout import JobLayout
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS, write_sections

SECTIONS = list(POSITIONS)
OK = "ok"
FEW = settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
SOME = settings(max_examples=40, deadline=None)


@contextmanager
def synthetic_job(**kwargs: Any) -> Iterator[Any]:
    """A job on three synthetic sections in a folder of its own."""
    import langslice.doors.jobs as jobs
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
        kwargs.setdefault("tasks", ["position", "transform", "nonlinear"])
        with langslice.create_job(
            folder, pixel_size_um=PIXEL_SIZE_UM, preprocess="none", **kwargs
        ) as job:
            yield job


def registered(job: Any) -> Any:
    """What a registration is: every section's record and the cutting angles."""
    state = json.loads(Path(job.folder, "state.json").read_text(encoding="utf-8"))
    return {"sections": state["slices"], "angles": state["cutting_angles_deg"]}


section_names = st.sampled_from(SECTIONS)
places = st.floats(min_value=0.02, max_value=0.23).map(lambda value: round(value, 3))
writes = st.one_of(
    st.tuples(st.just("position_sections"), section_names, places),
    st.tuples(
        st.just("interactive_transform"),
        section_names,
        st.floats(min_value=-30.0, max_value=30.0).map(lambda value: round(value, 2)),
    ),
    st.tuples(st.just("mark_damage"), section_names, st.booleans()),
)
steps = st.lists(st.one_of(writes, st.just(("undo",)), st.just(("redo",))), min_size=3, max_size=9)


def write(job: Any, step: tuple[Any, ...]) -> dict[str, Any]:
    tool, section, value = step
    if tool == "position_sections":
        return job.position_sections(sections=[{"id": section, "position_mm": value}], view=False)
    if tool == "interactive_transform":
        return job.interactive_transform(
            sections=[{"id": section, "rotation_deg": value}], view=False
        )
    return job.mark_damage(section=section, regions=["root"] if value else [], note="")


@FEW
@given(steps)
def test_undo_and_redo_walk_the_writes_one_at_a_time(script: list[tuple[Any, ...]]) -> None:
    """3b05dece and 73a6b738: every write that changes the registration is
    one undo step; undo restores the registration before it and redo the one
    after, in any order of calls."""
    with synthetic_job() as job:
        past = [registered(job)]
        ahead: list[Any] = []
        for step in script:
            if step[0] == "undo":
                reply = job.undo()
                if len(past) > 1:
                    assert reply["status"] == OK, reply
                    ahead.append(past.pop())
                else:
                    assert reply["status"] != OK, reply
            elif step[0] == "redo":
                reply = job.redo()
                if ahead:
                    assert reply["status"] == OK, reply
                    past.append(ahead.pop())
                else:
                    assert reply["status"] != OK, reply
            else:
                reply = write(job, step)
                assert reply["status"] == OK, reply
                if registered(job) != past[-1]:
                    past.append(registered(job))
                    ahead.clear()
            assert registered(job) == past[-1], step


turns = st.fixed_dictionaries(
    {
        "rotation_deg": st.floats(min_value=-40.0, max_value=40.0),
        "scale_x": st.floats(min_value=0.8, max_value=1.25),
        "scale_y": st.floats(min_value=0.8, max_value=1.25),
        "translate_x_mm": st.floats(min_value=-0.3, max_value=0.3),
        "translate_y_mm": st.floats(min_value=-0.3, max_value=0.3),
        "flip": st.booleans(),
    }
)


@FEW
@given(turns)
def test_an_identity_deformation_moves_no_point(turn: dict[str, Any]) -> None:
    """fec77a33: a warp written in the fit frame that moves nothing leaves
    the section's map to the atlas where the linear placement put it."""
    section = SECTIONS[0]
    with synthetic_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        moved = job.interactive_transform(sections=[{"id": section, **turn}], view=False)
        assert moved["status"] == OK, moved
        before = np.asarray(job.section_maps(section).coords, dtype=float)
        frame = job.context.frames.fit_frame(section)
        placed = frame.placed_atlas_to_section
        height, width = frame.image.shape[:2]
        cols, rows = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
        points = np.stack([cols, rows, np.ones_like(cols)], axis=-1)
        still = (points @ np.linalg.inv(placed).T)[..., :2].astype(np.float32)
        written = job.context.writes.set_deformations(
            [{"id": section, "map": still, "note": "identity"}]
        )
        assert section in written.written, written
        after = np.asarray(job.section_maps(section).coords, dtype=float)
    both = np.isfinite(before) & np.isfinite(after)
    assert both.mean() > 0.2
    voxel_um = 50.0
    assert float(np.abs(before[both] - after[both]).max()) < 0.1 * voxel_um


@FEW
@given(turns, turns)
def test_a_transform_written_twice_is_written_once(
    first: dict[str, Any], second: dict[str, Any]
) -> None:
    """ee62c43a and the mirror fixes: the values of interactive_transform are
    absolute, so the same call again changes nothing and a flip called off
    is no flip."""
    section = SECTIONS[1]
    with synthetic_job(positions=POSITIONS, tasks=["transform"]) as job:
        job.interactive_transform(sections=[{"id": section, **first}], view=False)
        once = registered(job)
        job.interactive_transform(sections=[{"id": section, **second}], view=False)
        again = job.interactive_transform(sections=[{"id": section, **first}], view=False)
        assert again["status"] == OK, again
        assert registered(job) == once


@SOME
@given(st.lists(st.booleans(), min_size=1, max_size=30))
def test_a_review_comments_number_is_never_handed_out_twice(adds: list[bool]) -> None:
    """209c63a5: a deleted comment's number never comes back."""

    class OneSectionStack:
        def by_id(self, section_id: str) -> object:
            return object()

    with (
        tempfile.TemporaryDirectory() as root,
        mock.patch.object(review, "section_key", lambda _state, _section: "key"),
    ):
        layout = JobLayout(Path(root))
        given_out: list[int] = []
        for add in adds:
            held = [comment.id for comment in review.read_comments(layout)]
            if add or not held:
                made = review.add_comment(layout, OneSectionStack(), "s1.png", [0, 0, 1, 1], "x")
                given_out.append(int(made.id))
            else:
                assert review.remove_comment(layout, held[len(held) // 2])
        assert given_out == sorted(set(given_out))


@FEW
@given(st.text(min_size=1, max_size=60).filter(lambda text: text.strip() != ""))
def test_a_note_in_any_script_survives_the_job_folder(text: str) -> None:
    """18aae0d1: every job file is UTF-8 whatever the computer's own code page."""
    with synthetic_job(positions=POSITIONS, tasks=["transform"]) as job:
        noted = job.note(text=text)
        assert noted["status"] == OK, noted
        folder = job.folder
        kept = noted["notes"][-1]
        job.close()
        with langslice.open_job(folder) as again:
            assert again.status()["status"] == OK
            state = json.loads(Path(folder, "state.json").read_text(encoding="utf-8"))
    assert state["notes"][-1] == kept
    assert text.strip() in kept


@FEW
@given(st.lists(st.tuples(section_names, places), min_size=1, max_size=5))
def test_a_second_handle_sees_what_the_first_wrote(moves: list[tuple[str, float]]) -> None:
    """1971c052 and da532b58: calls through different doors pick up each
    other's saved changes, write by write."""
    with synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as first:
        with langslice.open_job(first.folder) as second:
            for turn, (section, place) in enumerate(moves):
                writer, reader = (first, second) if turn % 2 == 0 else (second, first)
                wrote = writer.position_sections(
                    sections=[{"id": section, "position_mm": place}], view=False
                )
                assert wrote["status"] == OK, wrote
                rows = {row["id"]: row for row in reader.status()["rows"]}
                assert rows[section]["position_mm"] == place


@FEW
@given(st.permutations(SECTIONS), st.lists(places, min_size=3, max_size=3, unique=True))
def test_the_rows_follow_the_positions(order: list[str], given_places: list[float]) -> None:
    """3fc83e49 and b27ab491: the stack's order is its positions' order, and
    each gap to the next section is the difference of the two positions."""
    with synthetic_job(tasks=["position", "transform"]) as job:
        placed = [
            {"id": name, "position_mm": place}
            for name, place in zip(order, given_places, strict=True)
        ]
        wrote = job.position_sections(sections=placed, view=False)
        assert wrote["status"] == OK, wrote
        rows = job.status()["rows"]
    positions = [row["position_mm"] for row in rows]
    assert positions == sorted(positions)
    assert {row["id"]: row["position_mm"] for row in rows} == {
        entry["id"]: entry["position_mm"] for entry in placed
    }
    for row, following in zip(rows, rows[1:], strict=False):
        assert abs(row["delta_to_next_mm"] - (following["position_mm"] - row["position_mm"])) < 1e-6


FREEZABLE = ("position", "angles", "orientation", "affine", "damage")


def attempts(section: str) -> dict[str, tuple[str, dict[str, Any]]]:
    """One write per property: the tool that sets it and a call that would change it."""
    return {
        "position": (
            "position_sections",
            {"sections": [{"id": section, "position_mm": 0.12}], "view": False},
        ),
        "angles": (
            "position_sections",
            {"cutting_angles": {"pitch_deg": 2.0, "yaw_deg": 1.0}, "view": False},
        ),
        "orientation": (
            "interactive_transform",
            {"sections": [{"id": section, "flip": True}], "view": False},
        ),
        "affine": (
            "interactive_transform",
            {"sections": [{"id": section, "rotation_deg": 7.0}], "view": False},
        ),
        "damage": ("mark_damage", {"section": section, "regions": ["root"], "note": ""}),
    }


@FEW
@given(st.lists(st.sampled_from(FREEZABLE), unique=True, max_size=5), section_names)
def test_a_frozen_property_is_never_written(held: list[str], section: str) -> None:
    """192dba9d and ee62c43a: every write to a frozen property is refused
    with FROZEN or its tool is not offered, and every other write goes through."""
    with synthetic_job(
        positions=POSITIONS, tasks=["position", "transform"], frozen={"*": held}
    ) as job:
        for name, (tool, arguments) in attempts(section).items():
            before = registered(job)
            if tool not in job.verbs:
                assert name in held, (name, tool)
                continue
            reply = getattr(job, tool)(**arguments)
            if name in held:
                assert reply["status"] != OK and reply["error"] == "FROZEN", (name, reply)
                assert registered(job) == before
            else:
                assert reply["status"] == OK, (name, reply)
                assert registered(job) != before
