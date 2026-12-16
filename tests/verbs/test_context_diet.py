"""Replies that said the same thing every call now say it once."""

from __future__ import annotations

import pytest

from langslice.job.looking.machine import compact_process
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"
ENDS = [
    ((100.0, 100.0), (104.0, 102.0)),
    ((200.0, 120.0), (198.0, 123.0)),
    ((160.0, 150.0), (162.0, 154.0)),
]


def test_status_is_one_line_until_something_is_placed() -> None:
    with slab_job() as job:
        reply = job.status()
        assert "rows" not in reply
        assert reply["note"].startswith("3 sections, none placed yet")
    with slab_job(positions=POSITIONS) as job:
        assert len(job.status()["rows"]) == 3


@pytest.mark.slow
def test_set_landmarks_answers_with_the_pairs_it_changed_not_the_table() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        picture = job.look(mode="overlay", sections=[SECTION])["pictures"][0]["id"]

        def pair(atlas: tuple[float, float], section: tuple[float, float]) -> dict[str, object]:
            return {
                "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
                "section": {"picture": picture, "x": section[0], "y": section[1]},
            }

        first = job.set_landmarks(
            section=SECTION, pairs=[pair(*ENDS[0]), pair(*ENDS[1])], view=False
        )
        assert first["status"] == "ok" and len(first["landmarks"]) == 2
        second = job.set_landmarks(section=SECTION, pairs=[pair(*ENDS[2])], view=False)
        assert second["counts"]["total"] == 3
        assert len(second["landmarks"]) == 1
        listing = job.set_landmarks(section=SECTION, view=False)
        assert len(listing["landmarks"]) == 3


def test_a_process_is_named_by_its_job_or_a_short_command() -> None:
    here = compact_process(
        {"pid": 7, "job": "C:\\runs\\F25_opus_a", "command": "x" * 300, "memory_gb": 2.0}
    )
    assert here == {"pid": 7, "job": "F25_opus_a", "memory_gb": 2.0}
    other = compact_process(
        {
            "pid": 8,
            "job": None,
            "command": "C:\\Users\\a\\env\\python.exe -m langslice.runtime.executor service --x",
            "gpu_gb": 3.0,
        }
    )
    assert other["command"].startswith("python.exe -m langslice.runtime.executor")
    assert "C:" not in other["command"] and len(other["command"]) <= 48
