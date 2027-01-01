"""The window edits a project only through the project file's functions, marks
what the main agent changed, and serves only the images a project lists."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from langslice.gui.forms.projects import EditError, choices, edit
from langslice.gui.server import GuiServer
from langslice.gui.watch.jobs import JobList, JobWatcher
from langslice.gui.watch.projects import ProjectList, ProjectWatch, changes, chosen_folder
from langslice.job.project import (
    SEARCH_OFF,
    Project,
    add_images,
    assign,
    edited,
    new_project,
    read_project,
    write_project,
)


def _images(folder: Path, *names: str) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for index, name in enumerate(names):
        pixels = np.full((40, 60), 30 + 20 * index, dtype=np.uint8)
        pixels[10:30, 15:45] = 200
        Image.fromarray(pixels).save(folder / name)
        made.append(str((folder / name).resolve()))
    return made


def _project(tmp_path: Path) -> tuple[Path, list[str]]:
    files = _images(tmp_path / "Imaging", "A_s001.png", "A_s002.png", "A_s003.png", "B_s001.png")
    where = tmp_path / "exp"
    new_project(where, "exp")
    write_project(where, add_images(read_project(where), files))
    return where, files


def test_an_edit_applies_to_the_file_as_it_stands(tmp_path: Path) -> None:
    where, files = _project(tmp_path)
    watch = ProjectWatch(where)
    watch.write(edit({"op": "move", "images": files[1:3], "to": "A2"}))
    held = read_project(where)
    assert held.brains["A"].images == files[:1] and held.brains["A2"].images == files[1:3]
    watch.write(edit({"op": "merge", "brains": ["A2"], "into": "A"}))
    watch.write(edit({"op": "assign", "brain": "A", "agent": "agent-1"}))
    watch.write(edit({"op": "facts", "brains": ["A", "B"], "facts": {"notes": "left scored"}}))
    held = read_project(where)
    assert held.brains["A"].images == files[:3] and "A2" not in held.brains
    assert held.agents["agent-1"].brains == ["A"]
    assert held.brains["B"].notes == "left scored"


def test_moving_images_into_order_is_one_project_edit(tmp_path: Path) -> None:
    where, files = _project(tmp_path)
    watch = ProjectWatch(where)
    request = {"op": "move", "images": files[1:3], "to": "B"}
    before = read_project(where)
    with pytest.raises(EditError, match="order"):
        watch.write(edit({**request, "order": files[1:3]}))
    assert read_project(where) == before
    order = [files[1], files[3], files[2]]
    watch.write(edit({**request, "order": order}))
    after = read_project(where)
    assert after.revision == before.revision + 1
    assert after.brains["A"].images == files[:1]
    assert after.brains["B"].images == order
    with pytest.raises(EditError, match="selection"):
        watch.write(edit({**request, "images": ["gone.png"]}))


def test_added_images_wait_unsorted_until_moved_into_a_brain(tmp_path: Path) -> None:
    where, files = _project(tmp_path)
    loose = _images(tmp_path / "More", "C_s001.png", "C_s002.png")
    watch = ProjectWatch(where)
    watch.write(edit({"op": "add", "paths": [str(tmp_path / "More")], "group": "unsorted"}))
    view = watch.view()
    assert [row["path"] for row in view["unsorted"]] == loose
    assert set(view["project"]["brains"]) == {"A", "B"}
    order = [loose[0], *files[:3]]
    watch.write(edit({"op": "move", "images": loose[:1], "to": "A", "order": order}))
    watch.write(edit({"op": "unsort", "images": files[3:]}))
    held = read_project(where)
    assert held.brains["A"].images == order and "B" not in held.brains
    assert held.unsorted == [loose[1], files[3]]
    with pytest.raises(EditError, match="selection"):
        watch.write(edit({"op": "unsort", "images": ["gone.png"]}))


def test_an_idle_job_has_one_status_message(tmp_path: Path) -> None:
    job = tmp_path / "job.json"
    job.write_text("{}")
    watcher = JobWatcher(tmp_path, clock=lambda: job.stat().st_mtime + 900)
    assert watcher.status() == {"word": "Idle", "sentence": "No activity for 15 min."}


def test_an_edit_that_adds_a_problem_or_names_nothing_is_refused(tmp_path: Path) -> None:
    where, _ = _project(tmp_path)
    watch = ProjectWatch(where)
    for request in (
        {"op": "rename", "brain": "A", "to": "a/b"},
        {"op": "facts", "brain": "Z", "facts": {"notes": "x"}},
        {"op": "facts", "brain": "A", "facts": {"images": []}},
        {"op": "settings", "settings": {"thickness_um": "thick"}},
    ):
        with pytest.raises(EditError):
            watch.write(edit(request))
    with pytest.raises(EditError, match="no edit"):
        edit({"op": "launch"})
    assert read_project(where).revision == 2


def test_only_what_the_agent_wrote_is_marked(tmp_path: Path) -> None:
    where, _ = _project(tmp_path)
    watch = ProjectWatch(where, clock=lambda: 100.0)
    watch.read()
    watch.write(edit({"op": "settings", "settings": {"instructions": "mine"}}))
    assert watch.view()["marks"] == []
    thick = edited(read_project(where), {"op": "settings", "settings": {"thickness_um": 40}})
    write_project(where, assign(thick, "B", "agent-2"))
    marks = {(mark["kind"], mark["name"]) for mark in watch.view()["marks"]}
    assert marks == {("project", "thickness_um"), ("agent", "agent-2")}


def test_changes_name_new_reordered_and_dropped_brains(tmp_path: Path) -> None:
    files = _images(tmp_path, "A_s001.png", "A_s002.png", "B_s001.png")
    old = add_images(Project(name="p"), files[:2])
    reordered = old.model_copy(
        update={"brains": {"A": old.brains["A"].model_copy(update={"images": files[1::-1]})}}
    )
    assert [(m.kind, m.name) for m in changes(old, reordered, 0.0)] == [("order", "A")]
    grown = add_images(Project(name="p"), files[2:])
    found = {(m.kind, m.name) for m in changes(old, grown, 0.0)}
    assert found == {("brain", "B"), ("removed", "A")}


def test_a_chosen_folder_is_new_a_project_or_taken(tmp_path: Path) -> None:
    empty = tmp_path / "Exp12"
    empty.mkdir()
    (empty / "Thumbs.db").write_text("x")
    assert chosen_folder(str(empty)).state == "new"
    assert chosen_folder(str(tmp_path / "later")).state == "new"
    where, _ = _project(tmp_path)
    held = chosen_folder(str(where))
    assert (held.state, held.name) == ("project", "exp")
    taken = chosen_folder(str(tmp_path / "Imaging"))
    assert (taken.state, taken.items) == ("occupied", 4)
    (empty / "langslice-project.json").write_text("{}")
    assert chosen_folder(str(empty)).state == "unreadable"
    with pytest.raises(NotADirectoryError):
        chosen_folder(str(tmp_path / "Imaging" / "A_s001.png"))


def test_a_new_project_takes_an_empty_folder_and_opens_a_project_it_holds(tmp_path: Path) -> None:
    listed = ProjectList()
    folder = tmp_path / "Exp12 cFos"
    folder.mkdir()
    index, opened = listed.new(str(folder), "")
    assert not opened and read_project(folder).name == "Exp12 cFos"
    assert listed.new(str(folder), "Other") == (index, True)
    assert read_project(folder).name == "Exp12 cFos"
    _, files = _project(tmp_path)
    with pytest.raises(ValueError, match="already has files"):
        listed.new(str(Path(files[0]).parent), "Imaging")
    assert not (Path(files[0]).parent / "langslice-project.json").exists()
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "langslice-project.json").write_text("{")
    with pytest.raises(ValueError, match="not a LangSlice project"):
        listed.new(str(broken), "")


def test_the_server_makes_edits_and_shows_only_listed_images(tmp_path: Path) -> None:
    where, files = _project(tmp_path)
    stray = _images(tmp_path / "elsewhere", "secret.png")[0]
    server = GuiServer(JobList([]), projects=ProjectList())
    server.start()
    try:
        host = f"127.0.0.1:{server.port}"
        headers = {
            "Host": host,
            "Origin": f"http://{host}",
            "Content-Type": "application/json",
        }
        base = f"/{server.token}/"

        def post(resource: str, body: object) -> tuple[int, dict[str, Any]]:
            answer = server.post(base + resource, headers, json.dumps(body).encode())
            assert not isinstance(answer, int)
            code = answer[2] if len(answer) == 3 else 200
            return code, json.loads(answer[0])

        code, opened = post("projects/new", {"folder": str(where)})
        assert code == 200 and opened["index"] == 0 and opened["opened"] is True
        assert server.post(base + "projects/open", headers, b"{}") == 405
        series = tmp_path / "Myelin"
        scans = _images(series, "NM01_s002_10x_M.png", "NM01_s007_10x_M.png")
        request = {"op": "add", "paths": [str(series), *files], "group": "folder"}
        before = read_project(where)
        code, preview = post("projects/0/edit", {**request, "preview": True})
        assert code == 200 and preview == {"counts": {"Myelin": 2}}
        assert read_project(where) == before
        code, _ = post("projects/0/edit", request)
        assert code == 200 and read_project(where).brains["Myelin"].images == scans
        code, preview = post("projects/0/edit", {**request, "preview": True})
        assert code == 200 and preview == {"counts": {}}
        code, edited = post("projects/0/edit", {"op": "rename", "brain": "B", "to": "M17"})
        assert code == 200 and "M17" in edited["project"]["brains"]
        code, refused = post("projects/0/edit", {"op": "rename", "brain": "Q", "to": "R"})
        assert code == 400 and "no brain Q" in str(refused["error"])
        listed = server.answer(base + "projects", host)
        assert not isinstance(listed, int)
        rows = json.loads(listed[0])["projects"]
        assert [row["name"] for row in rows] == ["exp"] and rows[0]["state"] == "Setting up"
        thumb = server.answer(f"{base}projects/0/thumb?image={files[0]}", host)
        assert not isinstance(thumb, int) and thumb[1] == "image/jpeg"
        assert server.answer(f"{base}projects/0/thumb?image={stray}", host) == 404
        code, _ = post("projects/0/edit", {"op": "add", "paths": [stray], "group": "unsorted"})
        unsorted = server.answer(f"{base}projects/0/thumb?image={stray}", host)
        assert code == 200 and not isinstance(unsorted, int) and unsorted[1] == "image/jpeg"
        assert server.post(base + "projects/0/edit", {**headers, "Origin": "x"}, b"{}") == 403
        assert {atlas["species"] for atlas in choices()["atlases"]} >= {"Mouse", "Rat"}
        lines = {engine["name"]: engine["line"] for engine in choices()["engines"]}
        assert lines["Position and angle search"] == SEARCH_OFF
        assert lines["FireANTs"] == "Do not use FireANTs in this project."
    finally:
        server.close()


def test_the_run_says_what_each_agent_is_doing(tmp_path: Path) -> None:
    where, _ = _project(tmp_path)
    write_project(where, assign(read_project(where), "A", "agent-1"))
    job = where / "brains" / "A"
    (job / "logs").mkdir(parents=True)
    (job / "job.json").write_text("{}")
    sections = ["A_s001.png", "A_s002.png", "A_s003.png"]
    syn = "FireantsSyNRegistration"
    lines = [
        {
            "kind": "work_start",
            "call": "w1",
            "engine": syn,
            "sections": sections,
        },
        {
            "kind": "work_step",
            "call": "w1",
            "engine": syn,
            "section": sections[0],
        },
        {
            "kind": "work_step",
            "call": "w1",
            "engine": syn,
            "section": sections[1],
        },
    ]
    for done, line in enumerate(lines):
        line.update({"total": 3, "done": done, "at": "2026-12-13T21:00:00+00:00"})
    (job / "logs" / "events.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    listed = ProjectList([where])
    run = listed.run(0, JobList([]))
    assert run is not None
    doing = run["agents"]["agent-1"]["doing"]
    assert doing["title"] == "Warping sections with FireANTs"
    assert (doing["done"], doing["total"]) == (2, 3) and doing["sections"] == sections
    assert run["agents"]["agent-1"]["current"] == "A" and run["brains"]["B"]["doing"] is None


def _calibrated(path: Path, um_per_px: float) -> str:
    """A TIFF whose resolution tags say *um_per_px* (pixels per centimetre)."""
    Image.fromarray(np.full((40, 60), 120, dtype=np.uint8)).save(
        path, resolution=10000.0 / um_per_px, resolution_unit=3
    )
    return str(path.resolve())


def test_the_view_says_what_pixel_size_each_brain_s_files_record(tmp_path: Path) -> None:
    imaging = tmp_path / "Imaging"
    imaging.mkdir()
    a = [_calibrated(imaging / f"A_s00{n}.tif", 0.65) for n in (1, 2)]
    b = [_calibrated(imaging / "B_s001.tif", 0.65), _calibrated(imaging / "B_s002.tif", 1.3)]
    c = _images(imaging, "C_s001.png")
    where = tmp_path / "exp"
    new_project(where, "exp")
    write_project(where, add_images(read_project(where), [*a, *b, *c]))
    pixels = ProjectWatch(where).view()["pixels"]
    assert pixels["A"] == {"values": [0.65], "files": 2, "total": 2}
    assert pixels["B"] == {"values": [0.65, 1.3], "files": 2, "total": 2}
    assert pixels["C"] == {"values": [], "files": 0, "total": 1}


def test_added_slides_are_converted_beside_the_project_then_wait_unsorted(
    tmp_path: Path,
) -> None:
    """An add that holds a slide runs in the background (here at once): each scene becomes a
    section file in the project's ``converted`` folder, added unsorted, and the view says how
    the conversion went."""
    import tifffile

    where, _files = _project(tmp_path)
    slide = tmp_path / "Slides" / "M4.ome.tif"
    slide.parent.mkdir()
    with tifffile.TiffWriter(slide, ome=True) as tif:
        for value in (60, 120):
            tif.write(np.full((50, 70), value, np.uint8), metadata={"axes": "YX"})
    (tmp_path / "Slides" / "broken.czi").write_bytes(b"no")
    watch = ProjectWatch(where)
    request = {"op": "add", "paths": [str(slide.parent)], "group": "unsorted"}
    started: list[object] = []
    watch.convert(
        [str(slide.parent)],
        lambda images: edit({**request, "paths": images}),
        start=started.append,
    )
    assert watch.view()["conversion"]["active"]
    with pytest.raises(ValueError, match="still being converted"):
        watch.convert([str(slide)], lambda images: edit({**request, "paths": images}))
    work = started[0]
    assert callable(work)
    work()
    view = watch.view()
    unsorted = [Path(row["path"]) for row in view["unsorted"]]
    assert [path.name for path in unsorted] == ["M4_s01.ome.tif", "M4_s02.ome.tif"]
    assert all(path.is_relative_to(where / "converted") for path in unsorted)
    conversion = view["conversion"]
    assert not conversion["active"] and conversion["done"] == 2 and not conversion["error"]
    assert "broken.czi" in conversion["left_out"]


def test_a_second_window_cannot_take_a_port_already_served() -> None:
    first = GuiServer(JobList([]), projects=ProjectList())
    first.start()
    try:
        with pytest.raises(OSError):
            GuiServer(JobList([]), projects=ProjectList(), port=first.port)
    finally:
        first.close()
