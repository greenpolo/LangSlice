"""A job's saved pictures: numbered across stores, written before a save returns, found by
number from ``views.jsonl``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from langslice.core.pictures.picture import Picture
from langslice.job.folder.layout import JobLayout
from langslice.job.views import PictureRecord, ViewStore


def _entry(seq: int, tool: str = "look", **more: Any) -> dict[str, Any]:
    return {"seq": seq, "name": f"{seq:06d}_{tool}", "tool": tool, "call": seq, "path": "", **more}


def _lines(*entries: object) -> str:
    return "".join(
        (entry if isinstance(entry, str) else json.dumps(entry)) + "\n" for entry in entries
    )


def _picture(caption: str = "", sections: tuple[str, ...] = ()) -> Picture:
    return Picture(Image.new("RGB", (8, 6)), caption=caption, sections=sections, mode="overlay")


def test_an_index_is_read_by_number_past_lines_that_hold_no_picture(tmp_path: Path) -> None:
    index = tmp_path / "views.jsonl"
    index.write_text(
        _lines(
            _entry(1, caption="first"),
            "not json",
            {"name": "no number"},
            _entry(2, recipe={"args": {"mode": "overlay"}}, registrations={"s1.png": 3}),
            _entry(2, caption="a second line of the same number"),
            _entry(7, tool="zoom"),
        )
        + json.dumps(_entry(9)),
        encoding="utf-8",
    )
    store = ViewStore(JobLayout(tmp_path))

    assert [record.seq for record in store.records()] == [1, 2, 2, 7]
    second = PictureRecord.model_validate(_entry(2, recipe={"args": {"mode": "overlay"}}))
    assert store.lookup(2) == second
    assert store.lookup(9) is None and store.lookup(0) is None
    assert store.latest(exclude_tool="zoom") == second
    assert store.latest() == PictureRecord.model_validate(_entry(7, tool="zoom"))

    with index.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n" + _lines(_entry(10, caption="added")))
    assert store.lookup(9) == PictureRecord.model_validate(_entry(9))
    assert store.latest() == PictureRecord.model_validate(_entry(10, caption="added"))
    assert ViewStore(JobLayout(tmp_path / "none")).latest() is None


def test_two_stores_on_one_folder_number_their_pictures_apart(tmp_path: Path) -> None:
    layout = JobLayout(tmp_path)
    one, two = ViewStore(layout), ViewStore(layout)

    first = one.write(tool="look", pictures=[_picture("a", ("s0.png",)), _picture("b")])
    second = two.write(tool="script", pictures=[_picture()], arguments={"page": 1})
    third = one.write(tool="look", pictures=[_picture()])

    saved = [*first, *second, *third]
    assert [p.number for p in saved] == [1, 2, 3, 4]
    assert all(p.path is not None and p.path.is_file() for p in saved)
    line = json.loads((tmp_path / "views.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line == {
        "seq": 1,
        "name": "000001_look_overlay",
        "path": "sections/s0/views/000001_look_overlay",
        "tool": "look",
        "call": 1,
        "sections": ["s0.png"],
        "mode": "overlay",
        "caption": "a",
    }
    assert first[0].path == tmp_path / line["path"] / "view.jpg"
    held = first[1].path
    assert held is not None
    view = json.loads((held.parent / "view.json").read_text(encoding="utf-8"))
    assert (view["seq"], view["call"], view["index"], view["of"]) == (2, 1, 1, 2)
    assert two.lookup(4) is not None and [r.call for r in two.records()] == [1, 1, 2, 3]


def test_a_store_that_persists_nothing_numbers_after_the_folder_and_writes_nothing(
    tmp_path: Path,
) -> None:
    (tmp_path / "views.jsonl").write_text(_lines(_entry(1), _entry(2)), encoding="utf-8")
    store = ViewStore(JobLayout(tmp_path), persist=False)

    drawn = store.write(tool="look", pictures=[_picture("dry"), _picture()])

    assert [(p.number, p.path) for p in drawn] == [(3, None), (4, None)]
    assert [p.number for p in store.write(tool="look", pictures=[_picture()])] == [5]
    assert store.lookup(3) is None
    assert not (tmp_path / "views").exists() and not (tmp_path / "views.seq").exists()
