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
from langslice.gui.watch.folders import listing
from langslice.gui.watch.jobs import JobList
from langslice.gui.watch.projects import ProjectList, ProjectWatch, changes
from langslice.job.project import (
    EXPORT_PROGRAMS,
    Project,
    add_images,
    assign,
    new_project,
    read_project,
    set_project,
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
    watch.write(edit({"op": "split", "brain": "A", "from": files[1], "to": "A2"}))
    held = read_project(where)
    assert held.brains["A"].images == files[:1] and held.brains["A2"].images == files[1:3]
    watch.write(edit({"op": "merge", "brains": ["A2"], "into": "A"}))
    watch.write(edit({"op": "assign", "brain": "A", "agent": "agent-1"}))
    watch.write(edit({"op": "facts", "brains": ["A", "B"], "facts": {"notes": "left scored"}}))
    held = read_project(where)
    assert held.brains["A"].images == files[:3] and "A2" not in held.brains
    assert held.agents["agent-1"].brains == ["A"]
    assert held.brains["B"].notes == "left scored"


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
    write_project(where, assign(set_project(read_project(where), thickness_um=40), "B", "agent-2"))
    marks = {(mark["kind"], mark["name"]) for mark in watch.view()["marks"]}
    assert marks == {("project", "thickness_um"), ("agent", "agent-2")}


def _tiff(path: Path, um_per_px: float | None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((40, 60), 120, dtype=np.uint8)
    if um_per_px is None:
        Image.fromarray(pixels).save(path)
    else:
        per_cm = 10000.0 / um_per_px
        Image.fromarray(pixels).save(path, resolution=per_cm, resolution_unit=3)
    return str(path.resolve())


def test_the_view_gives_the_pixel_size_the_files_say(tmp_path: Path) -> None:
    folder = tmp_path / "Imaging"
    files = [
        _tiff(folder / "A_s001.tif", 0.65),
        _tiff(folder / "A_s002.tif", 0.65),
        _tiff(folder / "B_s001.tif", 1.3),
        _tiff(folder / "C_s001.tif", None),
    ]
    where = tmp_path / "exp"
    new_project(where, "exp")
    write_project(where, add_images(read_project(where), files))
    detected = ProjectWatch(where).view()["detected"]
    assert detected["brains"]["A"] == {"pixel_size_um": 0.65, "tagged": 2, "files": 2, "sizes": 1}
    assert detected["brains"]["B"]["pixel_size_um"] == 1.3
    assert detected["brains"]["C"] == {"pixel_size_um": None, "tagged": 0, "files": 1, "sizes": 0}
    assert detected["all"] == {"pixel_size_um": None, "tagged": 3, "files": 4, "sizes": 2}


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


def test_the_browser_lists_folders_and_images_in_natural_order(tmp_path: Path) -> None:
    _images(tmp_path, "s10.png", "s2.png")
    (tmp_path / "slide1").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    listed = listing(str(tmp_path))
    assert [entry["name"] for entry in listed["folders"]] == ["slide1"]
    assert [entry["name"] for entry in listed["images"]] == ["s2.png", "s10.png"]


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

        code, opened = post("projects/open", {"folder": str(where)})
        assert code == 200 and opened["index"] == 0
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
        assert server.post(base + "projects/0/edit", {**headers, "Origin": "x"}, b"{}") == 403
        assert {atlas["species"] for atlas in choices()["atlases"]} >= {"Mouse", "Rat"}
    finally:
        server.close()


def test_the_run_says_what_each_agent_is_doing(tmp_path: Path) -> None:
    where, _ = _project(tmp_path)
    write_project(where, assign(read_project(where), "A", "agent-1"))
    job = where / "brains" / "A"
    (job / "logs").mkdir(parents=True)
    (job / "job.json").write_text("{}")
    sections = ["A_s001.png", "A_s002.png", "A_s003.png"]
    lines = [
        {"kind": "work_start", "call": "w1", "engine": "fireants", "sections": sections},
        {"kind": "work_step", "call": "w1", "engine": "fireants", "section": sections[0]},
        {"kind": "work_step", "call": "w1", "engine": "fireants", "section": sections[1]},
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


def test_the_page_offers_every_export_program_and_lists_cell_tables(tmp_path: Path) -> None:
    assert [export["name"] for export in choices()["exports"]] == list(EXPORT_PROGRAMS)
    (tmp_path / "TH_cells.csv").write_text("section,x,y\n")
    (tmp_path / "notes.txt").write_text("x")
    assert [entry["name"] for entry in listing(str(tmp_path))["tables"]] == ["TH_cells.csv"]
