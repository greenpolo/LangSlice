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
    StaleProject,
    add_images,
    add_unsorted,
    agent_folder,
    assign,
    brain_folder,
    brain_spec,
    move_images,
    new_project,
    order_images,
    problems,
    propose_brains,
    read_project,
    remove_agent,
    remove_images,
    rename_brain,
    section_ids,
    set_agent,
    set_brain,
    set_project,
    time_spent,
    unassign,
    unassigned,
    unknown_pixel_sizes,
    unsort_images,
    write_project,
)


def _touch(folder: Path, *names: str) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for name in names:
        path = folder / name
        path.write_bytes(b"")
        made.append(str(path.resolve()))
    return made


def test_loose_images_group_by_the_name_before_the_section_number(tmp_path: Path) -> None:
    files = _touch(tmp_path, "F38_BDA_s007.png", "F38_BDA_s001.png", "F13_PHAL_s001.png")
    groups = propose_brains(files)
    assert list(groups) == ["F13_PHAL", "F38_BDA"]
    assert [Path(p).name for p in groups["F38_BDA"]] == ["F38_BDA_s001.png", "F38_BDA_s007.png"]


def test_images_named_only_by_number_take_their_folder(tmp_path: Path) -> None:
    files = _touch(tmp_path / "F38", "s001.tif", "s002.tif") + _touch(tmp_path / "F13", "s001.tif")
    assert sorted(propose_brains(files)) == ["F13", "F38"]


def test_one_brain_filed_by_slide_stays_one_brain(tmp_path: Path) -> None:
    files = _touch(tmp_path / "slide1", "F38_s001.tif") + _touch(
        tmp_path / "slide2", "F38_s013.tif"
    )
    assert list(propose_brains(files)) == ["F38"]


def test_a_shared_name_with_repeated_numbers_splits_by_folder(tmp_path: Path) -> None:
    files = _touch(tmp_path / "F38", "img_001.tif") + _touch(tmp_path / "F13", "img_001.tif")
    assert sorted(propose_brains(files)) == ["F13 img", "F38 img"]


def test_sections_numbered_before_an_image_id_group_by_folder(tmp_path: Path) -> None:
    files = _touch(tmp_path / "Mouse-01", "s002_102127698.png", "s008_102127620.png") + _touch(
        tmp_path / "Mouse-02", "s002_102292095.png", "s008_102292089.png"
    )
    groups = propose_brains(files)
    assert sorted(groups) == ["Mouse-01", "Mouse-02"]
    assert [Path(p).name for p in groups["Mouse-01"]] == [
        "s002_102127698.png",
        "s008_102127620.png",
    ]


def test_files_without_a_pixel_size_are_listed_until_one_is_given(tmp_path: Path) -> None:
    files = _touch(tmp_path / "F38", "s001.png", "s002.png")
    project = add_images(Project(name="p"), files)
    assert unknown_pixel_sizes(project) == {"F38": ["s001.png", "s002.png"]}
    one = set_brain(project, "F38", pixel_size_um={"s001.png": 5.6})
    assert unknown_pixel_sizes(one) == {"F38": ["s002.png"]}
    assert unknown_pixel_sizes(set_project(project, pixel_size_um=5.6)) == {}


def test_a_project_is_written_and_read_back(tmp_path: Path) -> None:
    folder = tmp_path / "Exp12"
    project = new_project(folder)
    assert project.name == "Exp12" and (folder / PROJECT_FILE).is_file()
    assert project.instructions == SEARCH_OFF
    assert (folder / "brains").is_dir() and (folder / "agents").is_dir()
    images = _touch(tmp_path / "scans", "F38_s001.tif", "F38_s002.tif")
    project = add_images(project, [str(tmp_path / "scans")])
    project = assign(project, "F38", "agent-1")
    written = write_project(folder, project)
    assert written.revision == project.revision + 1
    assert read_project(folder) == written
    assert written.brains["F38"].images == images
    with pytest.raises(FileExistsError):
        new_project(folder)


def test_images_already_in_a_brain_are_not_added_twice(tmp_path: Path) -> None:
    folder = tmp_path / "scans"
    _touch(folder, "F38_s001.tif")
    project = add_images(Project(name="p"), [str(folder)])
    again = add_images(project, [str(folder)], brain="other")
    assert again == project


def test_moving_every_image_out_of_a_brain_drops_it_and_its_agent_entry(tmp_path: Path) -> None:
    a = _touch(tmp_path, "A_s001.tif")
    b = _touch(tmp_path, "B_s001.tif")
    project = add_images(Project(name="p"), a + b)
    project = assign(project, "A", "agent-1")
    moved = move_images(project, a, "B")
    assert list(moved.brains) == ["B"] and moved.brains["B"].images == b + a
    assert moved.agents["agent-1"].brains == []


def test_order_rename_and_assign(tmp_path: Path) -> None:
    files = _touch(tmp_path, "A_s001.tif", "A_s002.tif")
    project = add_images(Project(name="p"), files)
    project = order_images(project, "A", list(reversed(files)))
    assert project.brains["A"].images == list(reversed(files))
    with pytest.raises(ValueError, match="exactly"):
        order_images(project, "A", files[:1])
    project = assign(project, "A", "agent-1")
    project = rename_brain(project, "A", "F38")
    assert list(project.brains) == ["F38"] and project.agents["agent-1"].brains == ["F38"]
    project = assign(project, "F38", "agent-2")
    assert project.agents["agent-1"].brains == [] and project.agents["agent-2"].brains == ["F38"]
    assert unassigned(project) == []


def test_two_files_of_one_brain_with_one_name_get_their_folder_in_front(tmp_path: Path) -> None:
    files = _touch(tmp_path / "slide1", "s01.tif") + _touch(tmp_path / "slide2", "s01.tif")
    project = add_images(Project(name="p"), files, brain="F38")
    assert list(section_ids(project.brains["F38"])) == ["slide1_s01.tif", "slide2_s01.tif"]


def test_problems_name_what_keeps_a_project_from_a_run(tmp_path: Path) -> None:
    files = _touch(tmp_path, "A_s001.tif")
    project = add_images(Project(name="p"), files)
    project = assign(project, "A", "agent-1")
    assert problems(project) == []
    Path(files[0]).unlink()
    broken = project.model_copy(
        update={"agents": {**project.agents, "agent-2": project.agents["agent-1"]}}
    )
    found = problems(broken)
    assert any("missing" in line for line in found)
    assert any("is on agents agent-1, agent-2" in line for line in found)


def test_a_write_from_a_stale_read_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "Exp"
    first = new_project(folder)
    write_project(folder, first.model_copy(update={"instructions": "the window's edit"}))
    with pytest.raises(StaleProject, match="read it again"):
        write_project(folder, first.model_copy(update={"instructions": "the agent's edit"}))
    assert read_project(folder).instructions == "the window's edit"


def test_a_brain_takes_the_project_defaults_it_does_not_set(tmp_path: Path) -> None:
    files = _touch(tmp_path, "F38_s001.png")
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
    assert spec.images == {"F38_s001.png": files[0]}
    assert spec.position.thickness_um == 50 and spec.position.interval_um == 250
    assert spec.inputs == {"pixel_size_um": 1.5}
    assert spec.atlas == "whs_sd_rat_39um" and spec.tasks == ["position"]
    assert spec.job_dir == spec.image_folder == str((tmp_path / "p" / "brains" / "F38").resolve())


def test_settings_facts_and_agents_change_through_their_functions(tmp_path: Path) -> None:
    files = _touch(tmp_path, "A_s001.tif", "A_s002.tif", "B_s001.tif")
    project = assign(add_images(Project(name="p"), files), "A", "agent-1")
    project = set_project(project, instructions="Left hemisphere is scored.", thickness_um=50)
    assert project.instructions == "Left hemisphere is scored." and project.thickness_um == 50
    project = set_brain(project, "B", notes="cut slightly with blade", stain="DAPI")
    assert project.brains["B"].notes == "cut slightly with blade"
    project = set_brain(project, "B", atlas="whs_sd_rat_39um")
    assert set_brain(project, "B", atlas=None).brains["B"].atlas is None
    project = set_agent(project, "agent-2", model="opus", effort="high")
    assert project.agents["agent-2"].model == "opus" and project.agents["agent-2"].brains == []
    with pytest.raises(ValueError, match="no setting"):
        set_project(project, brains={})
    with pytest.raises(ValueError, match="no fact"):
        set_brain(project, "A", images=[])
    with pytest.raises(ValueError):
        set_project(project, thickness_um="thick")
    with pytest.raises(KeyError):
        set_brain(project, "C", notes="x")
    assert unassign(project, "A").agents["agent-1"].brains == []
    assert "agent-1" not in remove_agent(project, "agent-1").agents


def test_unsorted_images_wait_in_no_brain_until_moved(tmp_path: Path) -> None:
    files = _touch(tmp_path / "scans", "A_s001.tif", "A_s002.tif", "B_s001.tif")
    project = add_unsorted(Project(name="p"), [str(tmp_path / "scans")])
    assert project.unsorted == files and project.brains == {}
    assert add_unsorted(project, files) == project
    project = move_images(project, files[:2], "A")
    assert project.brains["A"].images == files[:2] and project.unsorted == files[2:]
    assert add_unsorted(project, files[:1]) == project
    project = assign(add_images(project, files), "B", "agent-1")
    assert project.brains["B"].images == files[2:] and project.unsorted == []
    project = unsort_images(project, files[2:])
    assert "B" not in project.brains and project.unsorted == files[2:]
    assert project.agents["agent-1"].brains == [] and problems(project) == []
    assert remove_images(project, files[2:]).unsorted == []


def test_removing_images_drops_an_emptied_brain_from_its_agent(tmp_path: Path) -> None:
    files = _touch(tmp_path, "A_s001.tif", "A_s002.tif", "B_s001.tif")
    project = assign(add_images(Project(name="p"), files), "A", "agent-1")
    project = remove_images(project, [files[0]])
    assert project.brains["A"].images == [files[1]]
    project = remove_images(project, [files[1]])
    assert "A" not in project.brains and project.agents["agent-1"].brains == []
    assert all(Path(path).is_file() for path in files)


def test_a_new_project_is_remembered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listed = tmp_path / "recent_projects.jsonl"
    monkeypatch.setenv(RECENT_PROJECTS_ENV, str(listed))
    new_project(tmp_path / "p", "p")
    assert [Path(entry["folder"]) for entry in read_recent(listed)] == [(tmp_path / "p").resolve()]


def test_a_brains_cell_maps_become_its_jobs_cells(tmp_path: Path) -> None:
    files = _touch(tmp_path / "img", "A_s001.tif", "A_s002.tif")
    table = _touch(tmp_path / "cells", "A_cells.csv")[0]
    project = add_images(Project(name="p"), files)
    th = {"channel": "TH", "marker": "dopamine", "table": table}
    project = set_brain(project, "A", cells=[th])
    project = set_project(project, exports=["quint", "abba"])
    spec = brain_spec(tmp_path / "p", project, "A")
    assert spec.inputs["cells"] == [
        {"channel": "TH", "units": "px", "marker": "dopamine", "table": table}
    ]
    assert problems(project) == []
    gone = set_brain(project, "A", cells=[{"channel": "TH", "folder": str(tmp_path / "none")}])
    assert any("cell map TH" in problem for problem in problems(gone))
    with pytest.raises(ValueError):
        set_brain(project, "A", cells=[{"channel": "bad name!", "table": table}])
    with pytest.raises(ValueError):
        set_brain(project, "A", cells=[{"channel": "TH"}])
    with pytest.raises(ValueError):
        set_project(project, exports=["photoshop"])


def test_a_brain_whose_files_differ_gives_each_its_pixel_size(tmp_path: Path) -> None:
    files = _touch(tmp_path, "F38_s001.png", "F38_s007.png", "F38_s013.png")
    project = Project(name="p", pixel_size_um=9.0, brains={"F38": ProjectBrain(images=files)})
    project = set_brain(project, "F38", pixel_size_um={"F38_s001.png": 3.3, "F38_s007.png": 4.0})
    spec = brain_spec(tmp_path / "p", project, "F38")
    assert spec.inputs == {"pixel_size_um": {"F38_s001.png": 3.3, "F38_s007.png": 4.0}}


def test_pixel_sizes_naming_a_file_the_brain_lacks_are_a_problem(tmp_path: Path) -> None:
    files = _touch(tmp_path, "M14_s001.png", "M14_s002.png")
    project = Project(name="p", brains={"M14": ProjectBrain(images=files)})
    partial = set_brain(project, "M14", pixel_size_um={"M14_s001.png": 2.0})
    assert problems(partial) == []
    typo = set_brain(project, "M14", pixel_size_um={"M14_s01.png": 2.0})
    assert problems(typo) == ["brain M14: pixel sizes name files it lacks: M14_s01.png"]


def test_an_agents_time_is_its_own_setting_and_status_counts_from_its_latest_launch(
    tmp_path: Path,
) -> None:
    files = _touch(tmp_path, "A_s001.tif", "A_s002.tif")
    project = assign(add_images(Project(name="p"), files), "A", "agent-1")
    with pytest.raises(ValueError):
        set_agent(project, "agent-1", time_minutes=0)
    with pytest.raises(ValueError, match="needs time_minutes"):
        set_agent(project, "agent-1", pace="quick")
    folder = tmp_path / "experiment"
    folder.mkdir()
    write_project(folder, project)
    job = brain_folder(folder, "A")
    assert time_spent(job, 0.0) is None
    write_project(folder, set_agent(read_project(folder), "agent-1", time_minutes=90))
    assert read_project(folder).agents["agent-1"].pace == "balanced"
    write_project(folder, set_agent(read_project(folder), "agent-1", pace="long"))
    assert read_project(folder).agents["agent-1"].time_minutes == 90
    assert time_spent(job, 0.0) is None
    launches = agent_folder(folder, "agent-1") / "logs" / "launches"
    launches.mkdir(parents=True)
    prompt = launches / "000001_register.md"
    prompt.write_text("launch", encoding="utf-8")
    spent = time_spent(job, prompt.stat().st_mtime + 30 * 60)
    assert spent is not None
    assert round(spent.elapsed_minutes) == 30 and spent.target_minutes == 90
    assert time_spent(tmp_path / "elsewhere", 0.0) is None
