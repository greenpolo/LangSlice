"""A project groups images into brains, gives brains to agents, and is written
and read back whole; what keeps it from a run is said plainly."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.job.folder.recent import RECENT_PROJECTS_ENV
from langslice.job.folder.recent import read as read_recent
from langslice.job.project import (
    PROJECT_FILE,
    SEARCH_OFF,
    Project,
    ProjectBrain,
    StaleProjectError,
    add_images,
    assign,
    brain_spec,
    edited,
    move_images,
    new_project,
    problems,
    propose_brains,
    read_project,
    section_ids,
    unassigned,
    unknown_pixel_sizes,
    write_project,
)


def set_brain(project: Project, brain: str, **facts: object) -> Project:
    """*project* with brain *brain*'s facts changed, as ``set --brain`` changes them."""
    return edited(project, {"op": "facts", "brain": brain, "facts": facts})


def set_project(project: Project, **settings: object) -> Project:
    """*project* with its settings changed, as ``set`` changes them."""
    return edited(project, {"op": "settings", "settings": settings})


def touch(folder: Path, *names: str) -> list[str]:
    """Empty files *names* in *folder*, by their resolved paths."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")
    return [str((folder / name).resolve()) for name in names]


@pytest.mark.parametrize(
    ("files", "brains"),
    [
        ("F38_BDA_s007.png F38_BDA_s001.png F13_PHAL_s001.png", ["F13_PHAL", "F38_BDA"]),
        ("F38/s001.tif F38/s002.tif F13/s001.tif", ["F13", "F38"]),
        ("slide1/F38_s001.tif slide2/F38_s013.tif", ["F38"]),
        ("F38/img_001.tif F13/img_001.tif", ["F13 img", "F38 img"]),
        ("M1/s008_10212.png M1/s002_10218.png M2/s002_10229.png M2/s008_10222.png", ["M1", "M2"]),
    ],
    ids=["name-before-number", "number-only", "brain-by-slide", "shared-name", "image-id"],
)
def test_loose_images_group_into_brains_in_section_order(
    tmp_path: Path, files: str, brains: list[str]
) -> None:
    paths = [touch(tmp_path / Path(name).parent, Path(name).name)[0] for name in files.split()]
    groups = propose_brains(paths)
    assert sorted(groups) == brains
    for grouped in groups.values():
        assert [Path(path).name for path in grouped] == sorted(Path(path).name for path in grouped)


def test_a_project_is_written_read_back_remembered_and_refused_from_a_stale_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = tmp_path / "recent_projects.jsonl"
    monkeypatch.setenv(RECENT_PROJECTS_ENV, str(listed))
    folder = tmp_path / "Exp12"
    project = new_project(folder)
    assert project.name == "Exp12" and (folder / PROJECT_FILE).is_file()
    assert [Path(entry["folder"]) for entry in read_recent(listed)] == [folder.resolve()]
    assert project.instructions == SEARCH_OFF
    assert (folder / "brains").is_dir() and (folder / "agents").is_dir()
    images = touch(tmp_path / "scans", "F38_s001.tif", "F38_s002.tif")
    project = assign(add_images(project, [str(tmp_path / "scans")]), "F38", "agent-1")
    written = write_project(folder, project)
    assert written.revision == project.revision + 1 and read_project(folder) == written
    assert written.brains["F38"].images == images
    assert add_images(written, [str(tmp_path / "scans")], brain="other") == written
    write_project(folder, written.model_copy(update={"instructions": "the window's edit"}))
    with pytest.raises(StaleProjectError, match="read it again"):
        write_project(folder, written.model_copy(update={"instructions": "the agent's edit"}))
    assert read_project(folder).instructions == "the window's edit"
    with pytest.raises(FileExistsError):
        new_project(folder)


def test_brains_are_ordered_renamed_assigned_moved_and_emptied(tmp_path: Path) -> None:
    a = touch(tmp_path, "A_s001.tif", "A_s002.tif")
    b = touch(tmp_path, "B_s001.tif")
    project = assign(add_images(Project(name="p"), a + b), "A", "agent-1")
    project = edited(project, {"op": "order", "brain": "A", "images": a[::-1]})
    assert project.brains["A"].images == a[::-1]
    with pytest.raises(ValueError, match="exactly"):
        edited(project, {"op": "order", "brain": "A", "images": a[:1]})
    project = edited(project, {"op": "rename", "brain": "A", "to": "F38"})
    assert list(project.brains) == ["F38", "B"] and project.agents["agent-1"].brains == ["F38"]
    project = assign(project, "F38", "agent-2")
    assert project.agents["agent-1"].brains == [] and project.agents["agent-2"].brains == ["F38"]
    assert unassigned(project) == ["B"]
    removed = edited(project, {"op": "remove", "images": [a[0]]})
    assert removed.brains["F38"].images == [a[1]] and all(Path(path).is_file() for path in a)
    moved = move_images(removed, [a[1]], "B")
    assert list(moved.brains) == ["B"] and moved.brains["B"].images == [*b, a[1]]
    assert moved.agents["agent-2"].brains == []
    same = touch(tmp_path / "slide1", "s01.tif") + touch(tmp_path / "slide2", "s01.tif")
    held = add_images(Project(name="p"), same, brain="F38").brains["F38"]
    assert list(section_ids(held)) == ["slide1_s01.tif", "slide2_s01.tif"]


def test_problems_name_what_keeps_a_project_from_a_run(tmp_path: Path) -> None:
    files = touch(tmp_path, "M14_s001.png", "M14_s002.png")
    project = assign(add_images(Project(name="p"), files), "M14", "agent-1")
    assert problems(project) == []
    assert unknown_pixel_sizes(project) == {"M14": ["M14_s001.png", "M14_s002.png"]}
    partial = set_brain(project, "M14", pixel_size_um={"M14_s001.png": 2.0})
    assert problems(partial) == [] and unknown_pixel_sizes(partial) == {"M14": ["M14_s002.png"]}
    assert unknown_pixel_sizes(set_project(project, pixel_size_um=5.6)) == {}
    typo = set_brain(project, "M14", pixel_size_um={"M14_s01.png": 2.0})
    assert problems(typo) == ["brain M14: pixel sizes name files it lacks: M14_s01.png"]
    Path(files[0]).unlink()
    shared = {**project.agents, "agent-2": project.agents["agent-1"]}
    found = problems(project.model_copy(update={"agents": shared}))
    assert any("missing" in line for line in found)
    assert any("is on agents agent-1, agent-2" in line for line in found)


def test_a_brain_takes_the_project_defaults_it_does_not_set(tmp_path: Path) -> None:
    files = touch(tmp_path, "F38_s001.png", "F38_s007.png")
    project = Project(
        name="p",
        atlas="whs_sd_rat_39um",
        thickness_um=50,
        interval_um=300,
        pixel_size_um=1.5,
        tasks=["position"],
        brains={"F38": ProjectBrain(images=files, interval_um=250)},
    )
    spec = brain_spec(tmp_path / "p", project, "F38")
    assert spec.images == {"F38_s001.png": files[0], "F38_s007.png": files[1]}
    assert spec.position.thickness_um == 50 and spec.position.interval_um == 250
    assert spec.inputs.to_json() == {"pixel_size_um": 1.5}
    assert spec.atlas == "whs_sd_rat_39um" and spec.tasks == ["position"]
    assert spec.job_dir == spec.image_folder == str((tmp_path / "p" / "brains" / "F38").resolve())
    each = set_brain(project, "F38", pixel_size_um={"F38_s001.png": 3.3, "F38_s007.png": 4.0})
    own = brain_spec(tmp_path / "p", each, "F38").inputs.pixel_size_um
    assert own == {"F38_s001.png": 3.3, "F38_s007.png": 4.0}


def test_settings_facts_and_agents_change_through_their_functions(tmp_path: Path) -> None:
    files = touch(tmp_path, "A_s001.tif", "A_s002.tif", "B_s001.tif")
    project = assign(add_images(Project(name="p"), files), "A", "agent-1")
    project = set_project(project, instructions="Left hemisphere is scored.", thickness_um=50)
    assert project.instructions == "Left hemisphere is scored." and project.thickness_um == 50
    project = set_brain(project, "B", notes="cut slightly with blade", atlas="whs_sd_rat_39um")
    assert project.brains["B"].notes == "cut slightly with blade"
    assert set_brain(project, "B", atlas=None).brains["B"].atlas is None
    agent = {"op": "agent", "agent": "agent-2", "settings": {"model": "opus", "effort": "high"}}
    project = edited(project, agent)
    assert project.agents["agent-2"].model == "opus" and project.agents["agent-2"].brains == []
    for wrong, words in (
        (lambda: set_project(project, brains={}), "settings.brains"),
        (lambda: set_project(project, exports=["photoshop"]), "exports"),
    ):
        with pytest.raises(ValueError, match=words):
            wrong()
    assert edited(project, {"op": "unassign", "brain": "A"}).agents["agent-1"].brains == []
    assert "agent-1" not in edited(project, {"op": "remove_agent", "agent": "agent-1"}).agents


def test_a_brains_cell_maps_become_its_jobs_cells(tmp_path: Path) -> None:
    files = touch(tmp_path / "img", "A_s001.tif", "A_s002.tif")
    table = touch(tmp_path / "cells", "A_cells.csv")[0]
    th = {"channel": "TH", "marker": "dopamine", "table": table}
    project = set_brain(add_images(Project(name="p"), files), "A", cells=[th])
    spec = brain_spec(tmp_path / "p", project, "A")
    assert spec.inputs.cells == [{**th, "units": "px"}] and problems(project) == []
    gone = set_brain(project, "A", cells=[{"channel": "TH", "folder": str(tmp_path / "none")}])
    assert any("cell map TH" in problem for problem in problems(gone))
    for wrong in ({"channel": "bad name!", "table": table}, {"channel": "TH"}):
        with pytest.raises(ValueError, match="cells"):
            set_brain(project, "A", cells=[wrong])
