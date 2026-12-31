"""``langslice project``: the main agent edits a project with one command per
change, each answered with the project as it now stands, and prepares each
brain's job folder from it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import langslice
from langslice.cli.job.envelope import Envelope
from langslice.cli.project import call
from langslice.job.project import nothing_registered, read_project
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, write_sections


def _result(envelope: Envelope) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(json.dumps(envelope.to_dict(), default=str))
    assert data["ok"], data
    return data["result"]


def test_the_main_agent_builds_and_prepares_a_project(tmp_path: Path) -> None:
    scans = tmp_path / "scans"
    write_sections(scans)
    folder = str(tmp_path / "Exp12")
    _result(call(folder, "new", []))
    made = _result(call(folder, "add", [str(scans), "--brain", "F1"]))
    assert made["unassigned"] == ["F1"]
    _result(call(folder, "set", ["thickness_um=40", "instructions=Keep it calm."]))
    _result(call(folder, "set", ["--brain", "F1", "stain=DAPI"]))
    _result(call(folder, "set", ['programs=["codex"]']))
    shown = _result(call(folder, "assign", ["F1", "--agent", "agent-1", "--model", "opus"]))
    assert shown["unassigned"] == [] and shown["problems"] == []
    project = read_project(folder)
    assert project.thickness_um == 40 and project.instructions == "Keep it calm."
    assert project.brains["F1"].stain == "DAPI" and project.agents["agent-1"].model == "opus"
    assert project.programs == ["codex"]
    prepared = _result(call(folder, "prepare", [], atlas_loader=lambda _name: AllenSlab()))
    assert prepared["brains"]["F1"]["sections"] == 3 and prepared["failed"] == {}
    assert (Path(folder) / "brains" / "F1" / "state.json").is_file()


def test_a_brain_prepared_before_its_pixel_size_is_remade_until_it_holds_work(
    tmp_path: Path,
) -> None:
    scans = tmp_path / "scans"
    write_sections(scans)
    folder = str(tmp_path / "Exp12")
    _result(call(folder, "new", []))
    _result(call(folder, "add", [str(scans), "--brain", "F1"]))
    atlas = {"atlas_loader": lambda _name: AllenSlab()}
    first = _result(call(folder, "prepare", [], **atlas))
    assert first["brains"]["F1"]["remade"] is False
    _result(call(folder, "set", ["pixel_size_um=5.6"]))
    again = _result(call(folder, "prepare", [], **atlas))
    assert again["brains"]["F1"]["remade"] is True and again["failed"] == {}
    brain = Path(folder) / "brains" / "F1"
    assert nothing_registered(folder, "F1")
    with langslice.open_job(brain, atlas_loader=lambda _name: AllenSlab()) as job:
        placed = job.write([job.section(name).transform_from(TRUE_PLACEMENT) for name in POSITIONS])
        assert placed.ok, placed
    assert not nothing_registered(folder, "F1")
    _result(call(folder, "set", ["pixel_size_um=2.8"]))
    kept = _result(call(folder, "prepare", [], **atlas))
    assert "pixel_size_um differ" in kept["failed"]["F1"]


def test_refusals_say_what_to_do(tmp_path: Path) -> None:
    folder = str(tmp_path / "Exp")
    missing = call(folder, "show", []).to_dict()
    assert not missing["ok"] and "project" in missing["error"]["message"]
    call(folder, "new", [])
    unknown = call(folder, "assign", ["F9", "--agent", "agent-1"]).to_dict()
    assert unknown["error"]["code"] == "NOT_FOUND"
    per_brain = call(folder, "set", ["stain=DAPI"]).to_dict()
    assert (
        per_brain["error"]["code"] == "BAD_ARGUMENT" and "--brain" in per_brain["error"]["message"]
    )


def test_a_slide_added_to_a_project_is_one_brain_of_its_scenes(tmp_path: Path) -> None:
    """``add`` converts a slide's scenes into the project's ``converted`` folder and groups
    them as the slide's brain; a file it cannot read is named in the warnings."""
    import numpy as np
    import tifffile

    slide = tmp_path / "scans" / "BrainF.ome.tif"
    slide.parent.mkdir()
    with tifffile.TiffWriter(slide, ome=True) as tif:
        for value in (50, 90, 130):
            tif.write(np.full((40, 60), value, np.uint8), metadata={"axes": "YX"})
    broken = tmp_path / "scans" / "F8.nd2"
    broken.write_bytes(b"no")
    folder = tmp_path / "Exp"
    _result(call(str(folder), "new", []))
    envelope = call(str(folder), "add", [str(slide), str(broken)]).to_dict()
    assert envelope["ok"] and any("F8.nd2" in line for line in envelope["warnings"])
    images = read_project(folder).brains["BrainF"].images
    assert [Path(path).name for path in images] == [f"BrainF_s0{n}.ome.tif" for n in (1, 2, 3)]
    assert all(Path(path).is_relative_to(folder / "converted") for path in images)


def test_the_fresh_eyes_review_is_set_on_and_off_and_launches_a_critique_per_brain(
    tmp_path: Path,
) -> None:
    from langslice.cli.project import review_launch

    scans = tmp_path / "scans"
    write_sections(scans)
    folder = str(tmp_path / "Exp12")
    _result(call(folder, "new", []))
    _result(call(folder, "add", [str(scans), "--brain", "F1"]))
    assert read_project(folder).review is None
    _result(call(folder, "set", ['review={"model": "sonnet", "effort": "low"}']))
    review = read_project(folder).review
    assert review is not None and (review.model, review.effort, review.rounds) == (
        "sonnet",
        "low",
        2,
    )
    _result(call(folder, "set", ['review={"model": "sonnet", "effort": "low", "rounds": 1}']))
    launched = review_launch(Path(folder), read_project(folder))
    assert launched["model"] == "sonnet" and launched["rounds"] == 1
    assert launched["role"] == "review" and set(launched["critique"]) == {"F1"}
    prompt = launched["critique"]["F1"]
    assert "start_job(image_folder=" in prompt and "brains" in prompt and "change nothing" in prompt
    _result(call(folder, "set", ["review=null"]))
    assert read_project(folder).review is None
    refused = call(folder, "set", ["review"]).to_dict()
    assert not refused["ok"] and "KEY=VALUE" in refused["error"]["message"]
    unknown_setting = call(folder, "set", ["reviews=null"]).to_dict()
    assert not unknown_setting["ok"] and "reviews" in unknown_setting["error"]["message"]
