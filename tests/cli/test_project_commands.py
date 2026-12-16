"""``langslice project``: the main agent edits a project with one command per
change, each answered with the project as it now stands, and prepares each
brain's job folder from it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langslice.cli.job.envelope import Envelope
from langslice.cli.project import call
from langslice.job.project import read_project
from tests.allen_slab import AllenSlab
from tests.slab_job import write_sections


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
    _result(call(folder, "set", ["--thickness-um", "40", "--instructions", "Keep it calm."]))
    _result(call(folder, "set", ["--brain", "F1", "--stain", "DAPI"]))
    shown = _result(call(folder, "assign", ["F1", "--agent", "agent-1", "--model", "opus"]))
    assert shown["unassigned"] == [] and shown["problems"] == []
    project = read_project(folder)
    assert project.thickness_um == 40 and project.instructions == "Keep it calm."
    assert project.brains["F1"].stain == "DAPI" and project.agents["agent-1"].model == "opus"
    prepared = _result(call(folder, "prepare", [], atlas_loader=lambda _name: AllenSlab()))
    assert prepared["brains"]["F1"]["sections"] == 3 and prepared["failed"] == {}
    assert (Path(folder) / "brains" / "F1" / "state.json").is_file()


def test_refusals_say_what_to_do(tmp_path: Path) -> None:
    folder = str(tmp_path / "Exp")
    missing = call(folder, "show", []).to_dict()
    assert not missing["ok"] and "project" in missing["error"]["message"]
    call(folder, "new", [])
    unknown = call(folder, "assign", ["F9", "--agent", "agent-1"]).to_dict()
    assert unknown["error"]["code"] == "NOT_FOUND"
    per_brain = call(folder, "set", ["--stain", "DAPI"]).to_dict()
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
