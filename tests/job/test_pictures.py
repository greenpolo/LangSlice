"""A picture is one type wherever it is held, and it is saved one way.

A tool's reply gives its pictures as saved ``Picture`` objects.
"""

from __future__ import annotations

from tests.synthetic_job import POSITIONS, synthetic_job

FIRST, SECOND, THIRD = POSITIONS


def test_a_replys_pictures_are_saved_pictures_a_sheet_takes() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        looked = job.look(mode="overlay", sections=[FIRST, SECOND], sheet=False)
        assert len(looked.pictures) == 2
        assert all(
            picture.path is not None and picture.path.is_file() for picture in looked.pictures
        )
        assert [picture.number for picture in looked.pictures] == [
            entry["id"] for entry in looked["pictures"]
        ]
        sheet = job.pictures.show(job.pictures.sheet(looked.pictures, labels=["a", "b"]))[0]
        assert sheet.number == looked.pictures[1].number + 1
        assert job.zoom(picture=sheet.number, box=[10, 30, 100, 120])["status"] == "ok"
        idle = job.status()
        assert idle.pictures == [] and "pictures" not in idle
