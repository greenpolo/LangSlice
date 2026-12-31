"""Laws of a job folder on drawn call orders: positions order the stack, every property is the
agent's to write whatever the tasks, an identity deformation moves no point and a review
comment's number is never handed out twice."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from langslice.job import review
from langslice.job.folder.layout import JobLayout
from langslice.job.stack_files import stored_stack
from tests.slab_job import POSITIONS, moved_placement, registered, slab_job

SECTIONS = list(POSITIONS)
FEW = settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
places = st.floats(min_value=0.02, max_value=0.23).map(lambda value: round(value, 3))
VOXEL_UM = 50.0


def written(result: Any) -> bool:
    return result.ok and all(row["status"] == "ok" for row in result.rows)


@pytest.mark.parametrize("flip", [1.0, -1.0], ids=["upright", "mirrored"])
def test_an_identity_deformation_moves_no_point(flip: float) -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        start = job.section(SECTIONS[0])
        turn = moved_placement(start, rotate_deg=17.0, scale=(flip * 1.1, 0.9))
        assert written(job.write([start.transform_from(turn)]))
        before = np.asarray(job.section_maps(start.id).coords, dtype=float)
        section = job.section(start.id)
        still = section.native_xy(warp="linear").astype(np.float32)
        assert written(job.write([section.deformation_from(still, note="identity")]))
        after = np.asarray(job.section_maps(start.id).coords, dtype=float)
    both = np.isfinite(before) & np.isfinite(after)
    assert both.mean() > 0.2
    assert float(np.abs(before[both] - after[both]).max()) < 0.1 * VOXEL_UM


@FEW
@given(st.permutations(SECTIONS), st.lists(places, min_size=3, max_size=3, unique=True))
def test_the_rows_follow_the_positions(order: list[str], given_places: list[float]) -> None:
    with slab_job(tasks=["position", "transform"]) as job:
        moves = dict(zip(order, given_places, strict=True))
        assert written(job.write([job.section(name).placed_at(mm) for name, mm in moves.items()]))
        rows = job.status()["rows"]
    assert [row["id"] for row in rows] == sorted(moves, key=moves.__getitem__)
    assert {row["id"]: row["position_mm"] for row in rows} == moves
    for row, following in zip(rows, rows[1:], strict=False):
        gap = following["position_mm"] - row["position_mm"]
        assert abs(row["delta_to_next_mm"] - gap) < 1e-6


@FEW
@given(st.lists(st.sampled_from(["position", "transform", "nonlinear"]), min_size=1, unique=True))
def test_every_property_is_written_whatever_the_tasks(tasks: list[str]) -> None:
    """Restrictions are instructions: a write the tasks do not ask for still goes through."""
    with slab_job(positions=POSITIONS, tasks=tasks) as job:
        section = job.section(SECTIONS[1])
        attempts = [
            lambda: written(job.write([section.placed_at(0.12)])),
            lambda: written(job.write([], angles=(2.0, 1.0))),
            lambda: written(
                job.write([section.transform_from(moved_placement(section, rotate_deg=7.0))])
            ),
            lambda: job.mark_damage(section=section.id, regions=["root"])["status"] == "ok",
        ]
        for attempt in attempts:
            before = registered(job)
            assert attempt(), tasks
            assert registered(job) != before


@FEW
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
