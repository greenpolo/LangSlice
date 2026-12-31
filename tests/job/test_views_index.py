"""A job's saved pictures: numbered across stores and after the folder's, found by number."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from langslice.core.pictures.picture import Picture
from langslice.job.folder.layout import JobLayout
from langslice.job.views import ViewStore


def _picture(caption: str = "", sections: tuple[str, ...] = ()) -> Picture:
    return Picture(Image.new("RGB", (8, 6)), caption=caption, sections=sections, mode="overlay")


def test_two_stores_number_apart_after_the_index_and_find_pictures_by_number(
    tmp_path: Path,
) -> None:
    old = {"seq": 3, "name": "000003_look", "tool": "zoom", "call": 2, "path": ""}
    (tmp_path / "views.jsonl").write_text(f"{json.dumps(old)}\nnot json\n", encoding="utf-8")
    layout = JobLayout(tmp_path)
    one, two = ViewStore(layout), ViewStore(layout)

    first = one.write(tool="look", pictures=[_picture("a", ("s0.png",)), _picture("b")])
    second = two.write(tool="script", pictures=[_picture()], arguments={"page": 1})

    assert [p.number for p in [*first, *second]] == [4, 5, 6]
    assert all(p.path is not None and p.path.is_file() for p in [*first, *second])
    line = json.loads((tmp_path / "views.jsonl").read_text(encoding="utf-8").splitlines()[2])
    assert line == {
        "seq": 4,
        "name": "000004_look_overlay",
        "path": "sections/s0/views/000004_look_overlay",
        "tool": "look",
        "call": 3,
        "sections": ["s0.png"],
        "mode": "overlay",
        "caption": "a",
    }
    held = first[1].path
    assert held is not None
    view = json.loads((held.parent / "view.json").read_text(encoding="utf-8"))
    assert (view["seq"], view["call"], view["index"], view["of"]) == (5, 3, 1, 2)
    found = two.lookup(4)
    assert found is not None and found.caption == "a" and two.lookup(9) is None
    latest = one.latest(exclude_tool="script")
    assert latest is not None and latest.seq == 5


def test_a_store_that_persists_nothing_numbers_after_the_folder_and_writes_nothing(
    tmp_path: Path,
) -> None:
    (tmp_path / "views.jsonl").write_text('{"seq": 2}\n', encoding="utf-8")
    store = ViewStore(JobLayout(tmp_path), persist=False)

    drawn = store.write(tool="look", pictures=[_picture("dry"), _picture()])

    assert [(p.number, p.path) for p in drawn] == [(3, None), (4, None)]
    assert [p.number for p in store.write(tool="look", pictures=[_picture()])] == [5]
    assert not (tmp_path / "views").exists() and not (tmp_path / "views.seq").exists()
