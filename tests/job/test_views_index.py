"""A job's saved pictures are found by number from an index read as it grows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from langslice.core.pictures.picture import Picture
from langslice.job.folder.layout import JobLayout
from langslice.job.views import DiscardedViews, PictureRecord, ViewStore


def _entry(seq: int, tool: str = "look", **more: Any) -> dict[str, Any]:
    return {"seq": seq, "name": f"{seq:06d}_{tool}", "tool": tool, "call": seq, "path": "", **more}


def _lines(*entries: object) -> str:
    return "".join(
        (entry if isinstance(entry, str) else json.dumps(entry)) + "\n" for entry in entries
    )


def _by_reading_every_line(store: ViewStore, seq: int) -> PictureRecord | None:
    return next((record for record in store.records() if record.seq == seq), None)


def test_a_picture_is_found_as_reading_every_line_finds_it(tmp_path: Path) -> None:
    index = tmp_path / "views.jsonl"
    index.write_text(
        _lines(
            _entry(1, caption="first"),
            "not json",
            {"name": "no number"},
            _entry(2, recipe={"args": {"mode": "overlay"}}, registrations={"s1.png": 3}),
            "",
            _entry(2, caption="a second line of the same number"),
            _entry(3, tool="zoom", sections=["s1.png", "s2.png"], step=4),
        ),
        encoding="utf-8",
    )
    store = ViewStore(JobLayout(tmp_path))

    assert [record.seq for record in store.records()] == [1, 2, 2, 3]
    for seq in (1, 2, 3):
        found = store.lookup(seq)
        assert found is not None
        assert found == _by_reading_every_line(store, seq)
    assert store.lookup(2) == PictureRecord.from_entry(
        _entry(2, recipe={"args": {"mode": "overlay"}}, registrations={"s1.png": 3})
    )
    assert store.lookup(4) is None
    assert store.lookup(0) is None


def test_a_job_without_an_index_has_no_pictures(tmp_path: Path) -> None:
    store = ViewStore(JobLayout(tmp_path))

    assert store.lookup(1) is None
    assert store.latest() is None


def test_pictures_added_after_a_lookup_are_found(tmp_path: Path) -> None:
    index = tmp_path / "views.jsonl"
    index.write_text(_lines(_entry(1), _entry(2)), encoding="utf-8")
    store = ViewStore(JobLayout(tmp_path))
    assert store.lookup(3) is None
    assert store.latest() == PictureRecord.from_entry(_entry(2))

    with index.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(_lines(_entry(3, caption="added"), _entry(1, caption="a later line of 1")))

    assert store.lookup(3) == PictureRecord.from_entry(_entry(3, caption="added"))
    assert store.lookup(1) == PictureRecord.from_entry(_entry(1))
    assert store.latest() == PictureRecord.from_entry(_entry(3, caption="added"))


def test_the_latest_picture_is_the_highest_number_another_tool_drew(tmp_path: Path) -> None:
    (tmp_path / "views.jsonl").write_text(
        _lines(_entry(5), _entry(2), _entry(7, tool="zoom"), _entry(5, caption="again")),
        encoding="utf-8",
    )
    store = ViewStore(JobLayout(tmp_path))

    assert store.latest() == PictureRecord.from_entry(_entry(5))
    assert store.latest(exclude_tool=None) == PictureRecord.from_entry(_entry(7, tool="zoom"))
    assert store.latest(exclude_tool="look") == PictureRecord.from_entry(_entry(7, tool="zoom"))


def test_a_last_line_without_its_end_counts_and_is_read_again_once_ended(tmp_path: Path) -> None:
    index = tmp_path / "views.jsonl"
    index.write_text(_lines(_entry(1)) + json.dumps(_entry(2)), encoding="utf-8")
    store = ViewStore(JobLayout(tmp_path))
    assert store.lookup(2) == PictureRecord.from_entry(_entry(2))
    assert store.latest() == PictureRecord.from_entry(_entry(2))
    assert store.lookup(2) == _by_reading_every_line(store, 2)

    index.write_text(_lines(_entry(1)) + json.dumps(_entry(2))[:-4], encoding="utf-8")
    assert store.lookup(2) is None
    assert store.latest() == PictureRecord.from_entry(_entry(1))

    index.write_text(_lines(_entry(1), _entry(2), _entry(3)), encoding="utf-8")
    assert [store.lookup(seq) for seq in (1, 2, 3)] == [
        PictureRecord.from_entry(_entry(seq)) for seq in (1, 2, 3)
    ]


def test_an_index_written_anew_is_read_from_its_start(tmp_path: Path) -> None:
    index = tmp_path / "views.jsonl"
    index.write_text(_lines(_entry(1), _entry(2), _entry(3)), encoding="utf-8")
    store = ViewStore(JobLayout(tmp_path))
    assert store.lookup(3) is not None

    index.write_text(_lines(_entry(8)), encoding="utf-8")
    assert store.lookup(3) is None
    assert store.lookup(8) == PictureRecord.from_entry(_entry(8))
    assert store.latest() == PictureRecord.from_entry(_entry(8))

    index.write_text(_lines(_entry(4), _entry(5), _entry(6), _entry(7)), encoding="utf-8")
    assert store.lookup(8) is None
    assert store.lookup(6) == PictureRecord.from_entry(_entry(6))
    assert store.latest() == PictureRecord.from_entry(_entry(7))


def test_a_lookup_parses_the_lines_added_since_the_last_and_the_one_it_wants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "views.jsonl"
    index.write_text(_lines(*(_entry(seq) for seq in range(1, 41))), encoding="utf-8")
    store = ViewStore(JobLayout(tmp_path))
    parsed: list[int] = []
    from_entry = PictureRecord.from_entry

    def counted(entry: dict[str, Any]) -> PictureRecord:
        parsed.append(int(entry["seq"]))
        return from_entry(entry)

    monkeypatch.setattr(PictureRecord, "from_entry", staticmethod(counted))

    assert store.lookup(40) is not None
    assert len(parsed) == 41
    parsed.clear()

    assert store.lookup(7) is not None
    assert store.latest() is not None
    assert parsed == [7, 40]
    parsed.clear()

    with index.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(_lines(_entry(41), _entry(42)))
    assert store.lookup(41) is not None
    assert parsed == [41, 42, 41]


def test_a_dry_run_finds_the_pictures_it_drew_after_the_folders(tmp_path: Path) -> None:
    (tmp_path / "views.jsonl").write_text(_lines(_entry(1), _entry(2)), encoding="utf-8")
    store = DiscardedViews(JobLayout(tmp_path))

    names = store.save(tool="look", pictures=[Picture(Image.new("RGB", (8, 8)), caption="dry")])

    assert names == ["000003_look"]
    drawn = store.lookup(3)
    assert drawn is not None and drawn.caption == "dry" and drawn.picture is not None
    assert store.latest() == drawn
    assert store.lookup(2) == PictureRecord.from_entry(_entry(2))
    assert not (tmp_path / "views").exists()
