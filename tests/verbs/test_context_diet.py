"""A reply says once what would be the same on every call."""

from __future__ import annotations

from tests.refusals import refused
from tests.slab_job import POSITIONS, place_affine, slab_job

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


def test_set_landmarks_replaces_the_whole_list_and_answers_with_it_not_the_table() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        picture = job.look(mode="overlay", sections=[SECTION])["pictures"][0]["id"]

        def pair(atlas: tuple[float, float], section: tuple[float, float]) -> dict[str, object]:
            return {
                "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
                "section": {"picture": picture, "x": section[0], "y": section[1]},
            }

        first = job.set_landmarks(
            section=SECTION, pairs=[pair(*ENDS[0]), pair(*ENDS[1])], view=False
        )
        assert first["status"] == "ok" and "rows" not in first
        assert [row["id"] for row in first["landmarks"]] == ["L1", "L2"]
        every = job.set_landmarks(section=SECTION, pairs=[pair(*end) for end in ENDS], view=False)
        assert [row["id"] for row in every["landmarks"]] == ["L1", "L2", "L3"]
        one = job.set_landmarks(section=SECTION, pairs=[pair(*ENDS[2])], view=False)
        assert one["written"] and len(one["landmarks"]) == 1
        listing = job.set_landmarks(section=SECTION, view=False)
        assert not listing["written"] and len(listing["landmarks"]) == 1
        with refused(r"Unknown key\(s\) in pairs\[0\]: id"):
            job.set_landmarks(section=SECTION, pairs=[{"id": "L1", **pair(*ENDS[0])}], view=False)
        with refused("whole list"):
            job.set_landmarks(section=SECTION, delete=["L1"], view=False)
        cleared = job.set_landmarks(section=SECTION, delete=["all"], view=False)
        assert cleared["written"] and cleared["landmarks"] == []

