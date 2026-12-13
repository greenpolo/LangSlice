"""A project groups images into brains, gives brains to agents, and is written
and read back whole; what keeps it from a run is said plainly."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.job.project import (
    PROJECT_FILE,
    Project,
    ProjectBrain,
    StaleProject,
    add_images,
    assign,
    brain_spec,
    move_images,
    new_project,
    order_images,
    problems,
    propose_brains,
    read_project,
    rename_brain,
    section_ids,
    split_unassigned,
    unassigned,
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


def test_a_project_is_written_and_read_back(tmp_path: Path) -> None:
    folder = tmp_path / "Exp12"
    project = new_project(folder)
    assert project.name == "Exp12" and (folder / PROJECT_FILE).is_file()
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


def test_brains_no_agent_registers_are_split_over_the_agents(tmp_path: Path) -> None:
    files = _touch(tmp_path, "A_s001.tif", "B_s001.tif", "C_s001.tif")
    project = add_images(Project(name="p"), files)
    alone = split_unassigned(project)
    assert alone.agents["agent-1"].brains == ["A", "B", "C"]
    two = assign(assign(project, "A", "agent-1"), "B", "agent-1")
    two = two.model_copy(
        update={
            "agents": {
                **two.agents,
                "agent-2": two.agents["agent-1"].model_copy(update={"brains": []}),
            }
        }
    )
    split = split_unassigned(two)
    assert split.agents["agent-2"].brains == ["C"] and unassigned(split) == []
