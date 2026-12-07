"""A picture is one type wherever it is held, and it is saved one way.

A tool's reply gives its pictures as saved ``Picture`` objects; a plugin tool
saves a picture at once with the call a script uses, and a picture saved that
way and then returned reaches the caller under the number it already has.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.core.plugins import ToolError
from langslice.core.refusal import RefusalCode
from langslice.plugins.picture import Picture
from tests.synthetic_job import POSITIONS, synthetic_job

FIRST, SECOND, THIRD = POSITIONS


def test_a_tool_saves_a_picture_at_once_and_returns_it_under_the_same_number() -> None:
    with synthetic_job(positions=POSITIONS, plugins=["tests.picture_plugin:tools"]) as job:
        reply = job.show_overlays(sections=[FIRST, SECOND])
        assert reply["status"] == "ok", reply
        early, late = reply.pictures
        assert isinstance(early, Picture) and early.number == reply["early"]
        assert early.path == Path(reply["early_path"]) and early.path.is_file()
        assert "shown early" in early.caption and "returned" in late.caption
        assert reply["aside"] == early.number + 1 and late.number == early.number + 2
        assert [entry["id"] for entry in reply["pictures"]] == [early.number, late.number]
        assert [entry["path"] for entry in reply["pictures"]] == [str(early.path), str(late.path)]
        assert late.path is not None and late.path.is_file()
        aside = job.pictures.saved(reply["aside"])
        assert "kept aside" in aside.caption and aside.path is not None
        assert aside.path.parent.name.endswith("show_overlays_overlay")
        with pytest.raises(ToolError) as refused:
            job.pictures.saved(late.number + 1)
        assert refused.value.code == RefusalCode.NOT_FOUND
        assert job.zoom(picture=early.number, box=[10, 10, 120, 120])["status"] == "ok"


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
