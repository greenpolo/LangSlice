"""The laws of a job folder that past fixes restored, on generated call orders.

Each test opens the small synthetic brain and names the fix whose bug it
would have caught.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import langslice
from langslice.job import review
from langslice.job.folder.layout import JobLayout
from tests.synthetic_job import POSITIONS, synthetic_job

SECTIONS = list(POSITIONS)
OK = "ok"
FEW = settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
SOME = settings(max_examples=40, deadline=None)


def registered(job: Any) -> Any:
    """What a registration is: every section's record and the cutting angles."""
    state = json.loads(Path(job.folder, "state.json").read_text(encoding="utf-8"))
    return {"sections": state["slices"], "angles": state["cutting_angles_deg"]}


section_names = st.sampled_from(SECTIONS)
places = st.floats(min_value=0.02, max_value=0.23).map(lambda value: round(value, 3))


def outcome(result: Any) -> str:
    """``ok``, or the refusal code of a write or of its first refused row."""
    if not result.accepted:
        return str(result.error)
    return next((str(row["error"]) for row in result.rows if "error" in row), OK)


def turned(job: Any, section: str, turn: dict[str, Any]) -> Any:
    """The section's whole in-plane transform set by *turn*'s knobs, as a
    script writes it."""
    flip = -1.0 if turn.get("flip") else 1.0
    return job.write(
        [
            job.section(section).adjusted(
                rotate_deg=turn.get("rotation_deg", 0.0),
                scale=(flip * turn.get("scale_x", 1.0), turn.get("scale_y", 1.0)),
                shift_mm=(turn.get("translate_x_mm", 0.0), turn.get("translate_y_mm", 0.0)),
                start="identity",
            )
        ]
    )


def placed(job: Any, moves: list[tuple[str, float]]) -> Any:
    return job.write([job.section(section).placed_at(place) for section, place in moves])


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
        moved = turned(job, section, turn)
        assert outcome(moved) == OK, moved
        before = np.asarray(job.section_maps(section).coords, dtype=float)
        frame = job.context.section(section).frame()
        placed = frame.placed_atlas_to_section
        height, width = frame.image.shape[:2]
        cols, rows = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
        points = np.stack([cols, rows, np.ones_like(cols)], axis=-1)
        still = (points @ np.linalg.inv(placed).T)[..., :2].astype(np.float32)
        written = job.write([job.section(section).deformation_from(still, note="identity")])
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
    """ee62c43a and the mirror fixes: a transform from the identity is
    absolute, so the same write again changes nothing and a flip called off
    is no flip."""
    section = SECTIONS[1]
    with synthetic_job(positions=POSITIONS, tasks=["transform"]) as job:
        untouched = registered(job)
        turned(job, section, first)
        once = registered(job)
        assert once != untouched
        moved = turned(job, section, second)
        assert outcome(moved) == OK, moved
        again = turned(job, section, first)
        assert outcome(again) == OK, again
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
@given(
    st.text(st.characters(exclude_categories=("Cc", "Cs")), min_size=1, max_size=60).filter(
        lambda text: text.strip() != ""
    )
)
def test_a_note_in_any_script_survives_the_job_folder(text: str) -> None:
    """18aae0d1: every job file is UTF-8 whatever the computer's own code page."""
    section = SECTIONS[0]
    with synthetic_job(positions=POSITIONS, tasks=["transform"]) as job:
        noted = job.mark_damage(section=section, regions=["root"], note=text)
        assert noted["status"] == OK, noted
        folder = job.folder
        job.close()
        with langslice.open_job(folder) as again:
            assert again.status()["status"] == OK
            state = json.loads(Path(folder, "state.json").read_text(encoding="utf-8"))
    row = next(row for row in state["slices"] if row["id"] == section)
    assert text.strip() in json.dumps(row, ensure_ascii=False)


@FEW
@given(st.lists(st.tuples(section_names, places), min_size=1, max_size=5))
def test_a_second_handle_sees_what_the_first_wrote(moves: list[tuple[str, float]]) -> None:
    """1971c052 and da532b58: calls through different doors pick up each
    other's saved changes, write by write."""
    with synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as first:
        with langslice.open_job(first.folder) as second:
            for turn, (section, place) in enumerate(moves):
                writer, reader = (first, second) if turn % 2 == 0 else (second, first)
                wrote = placed(writer, [(section, place)])
                assert outcome(wrote) == OK, wrote
                rows = {row["id"]: row for row in reader.status()["rows"]}
                assert rows[section]["position_mm"] == place


@FEW
@given(st.permutations(SECTIONS), st.lists(places, min_size=3, max_size=3, unique=True))
def test_the_rows_follow_the_positions(order: list[str], given_places: list[float]) -> None:
    """3fc83e49 and b27ab491: the stack's order is its positions' order, and
    each gap to the next section is the difference of the two positions."""
    with synthetic_job(tasks=["position", "transform"]) as job:
        moves = list(zip(order, given_places, strict=True))
        wrote = placed(job, moves)
        assert outcome(wrote) == OK, wrote
        rows = job.status()["rows"]
    positions = [row["position_mm"] for row in rows]
    assert positions == sorted(positions)
    assert {row["id"]: row["position_mm"] for row in rows} == dict(moves)
    for row, following in zip(rows, rows[1:], strict=False):
        assert abs(row["delta_to_next_mm"] - (following["position_mm"] - row["position_mm"])) < 1e-6


FREEZABLE = ("position", "angles", "orientation", "affine", "damage")


def attempts(job: Any, section: str) -> dict[str, Callable[[], str]]:
    """One write per property: a call that would change it, answering its outcome."""
    return {
        "position": lambda: outcome(placed(job, [(section, 0.12)])),
        "angles": lambda: outcome(job.write([], angles=(2.0, 1.0))),
        "orientation": lambda: outcome(turned(job, section, {"flip": True})),
        "affine": lambda: outcome(turned(job, section, {"rotation_deg": 7.0})),
        "damage": lambda: (
            str(job.mark_damage(section=section, regions=["root"], note="").get("error") or OK)
            if "mark_damage" in job.verbs
            else "FROZEN"
        ),
    }


@FEW
@given(st.lists(st.sampled_from(FREEZABLE), unique=True, max_size=5), section_names)
def test_a_frozen_property_is_never_written(held: list[str], section: str) -> None:
    """192dba9d and ee62c43a: every write to a frozen property is refused
    with FROZEN (or its tool is not offered), and every other write goes
    through. A script mirrors a section through its transform, so a frozen
    transform holds its orientation too."""
    with synthetic_job(
        positions=POSITIONS, tasks=["position", "transform"], frozen={"*": held}
    ) as job:
        for name, attempt in attempts(job, section).items():
            before = registered(job)
            said = attempt()
            if name in held or (name == "orientation" and "affine" in held):
                assert said == "FROZEN", (name, said)
                assert registered(job) == before
            else:
                assert said == OK, (name, said)
                assert registered(job) != before
