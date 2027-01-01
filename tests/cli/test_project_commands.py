"""``langslice project``: the main agent edits a project with one command per change, each
answered with the project as it now stands, and prepares each brain's job folder from it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

import langslice
from langslice.cli.job.envelope import Envelope, to_json
from langslice.cli.project import call, review_launch
from langslice.job.project import nothing_registered, read_project
from tests.allen_slab import allen_slab
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, write_sections


def result(envelope: Envelope) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(json.dumps(to_json(envelope), default=str))
    assert data["ok"], data
    return data["result"]


def refusal(envelope: Envelope) -> str:
    data = to_json(envelope)
    assert not data["ok"], data
    return data["error"]["message"]


@pytest.fixture
def project(tmp_path: Path) -> str:
    """A new project holding the slab's three sections as brain ``F1``."""
    write_sections(tmp_path / "scans")
    folder = str(tmp_path / "Exp12")
    assert "project" in refusal(call(folder, "show", []))
    result(call(folder, "new", []))
    added = result(call(folder, "add", [str(tmp_path / "scans"), "--brain", "F1"]))
    assert added["unassigned"] == ["F1"]
    return folder


def test_the_main_agent_builds_and_prepares_a_project(project: str) -> None:
    settings = ["thickness_um=40", "instructions=Keep it calm.", 'programs=["codex"]']
    result(call(project, "set", settings))
    result(call(project, "set", ["--brain", "F1", "stain=DAPI"]))
    assert "--brain" in refusal(call(project, "set", ["stain=DAPI"]))
    assert "F9" in refusal(call(project, "assign", ["F9", "--agent", "agent-1"]))
    shown = result(call(project, "assign", ["F1", "--agent", "agent-1", "--model", "opus"]))
    assert shown["unassigned"] == [] and shown["problems"] == []
    held = read_project(project)
    assert (held.thickness_um, held.instructions, held.programs) == (40, "Keep it calm.", ["codex"])
    assert held.brains["F1"].stain == "DAPI" and held.agents["agent-1"].model == "opus"
    prepared = result(call(project, "prepare", [], atlas_loader=allen_slab))
    brain = prepared["brains"]["F1"]
    assert brain["sections"] == 3 and brain["remade"] is False
    assert prepared["failed"] == {} and (Path(project) / "brains" / "F1" / "stack.json").is_file()


def test_a_brain_is_remade_for_a_new_pixel_size_until_it_holds_work(project: str) -> None:
    result(call(project, "prepare", [], atlas_loader=allen_slab))
    result(call(project, "set", ["pixel_size_um=5.6"]))
    again = result(call(project, "prepare", [], atlas_loader=allen_slab))
    assert again["brains"]["F1"]["remade"] is True and again["failed"] == {}
    assert nothing_registered(project, "F1")
    with langslice.open_job(Path(project) / "brains" / "F1", atlas_loader=allen_slab) as job:
        assert job.write(
            [job.section(name).transform_from(TRUE_PLACEMENT) for name in POSITIONS]
        ).ok
    assert not nothing_registered(project, "F1")
    result(call(project, "set", ["pixel_size_um=2.8"]))
    kept = result(call(project, "prepare", [], atlas_loader=allen_slab))
    assert "pixel_size_um differ" in kept["failed"]["F1"]


def test_the_fresh_eyes_review_is_set_on_and_off_and_launches_a_critique_per_brain(
    project: str,
) -> None:
    assert read_project(project).review is None
    result(call(project, "set", ['review={"model": "sonnet", "effort": "low"}']))
    review = read_project(project).review
    assert review is not None and (review.model, review.effort, review.rounds) == (
        "sonnet",
        "low",
        2,
    )
    result(call(project, "set", ['review={"model": "sonnet", "effort": "low", "rounds": 1}']))
    launched = review_launch(Path(project), read_project(project))
    assert (launched["model"], launched["rounds"], launched["role"]) == ("sonnet", 1, "review")
    prompt = launched["critique"]["F1"]
    assert set(launched["critique"]) == {"F1"} and "start_job(image_folder=" in prompt
    assert "brains" in prompt and "change nothing" in prompt
    result(call(project, "set", ["review=null"]))
    assert read_project(project).review is None
    assert "KEY=VALUE" in refusal(call(project, "set", ["review"]))
    assert "reviews" in refusal(call(project, "set", ["reviews=null"]))


def test_a_slide_added_to_a_project_is_one_brain_of_its_scenes(tmp_path: Path) -> None:
    """``add`` converts a slide's scenes into the project's ``converted`` folder and groups
    them as the slide's brain; a file it cannot read is named in the warnings."""
    slide = tmp_path / "scans" / "BrainF.ome.tif"
    slide.parent.mkdir()
    with tifffile.TiffWriter(slide, ome=True) as tif:
        for value in (50, 90, 130):
            tif.write(np.full((40, 60), value, np.uint8), metadata={"axes": "YX"})
    broken = tmp_path / "scans" / "F8.nd2"
    broken.write_bytes(b"no")
    folder = tmp_path / "Exp"
    result(call(str(folder), "new", []))
    envelope = to_json(call(str(folder), "add", [str(slide), str(broken)]))
    assert envelope["ok"] and any("F8.nd2" in line for line in envelope["warnings"])
    images = [Path(path) for path in read_project(folder).brains["BrainF"].images]
    assert [path.name for path in images] == [f"BrainF_s0{n}.ome.tif" for n in (1, 2, 3)]
    assert all(path.is_relative_to(folder / "converted") for path in images)
