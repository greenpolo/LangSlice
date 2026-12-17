"""The built-in agent is given a way to write positions and transforms and a way to submit,
and a run that uses only the tools it is given reaches a submitted job: nothing about the
door stops it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import langslice
from langslice.agent.engine import agent_tools
from langslice.agent.view_options import view_edge_limit
from langslice.job.folder.opening import read_spec
from langslice.job.job import Job
from langslice.verbs.build import build_tools
from langslice.verbs.jobs import create
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS

WRITES_THE_REGISTRATION = """
import sys
sys.path.insert(0, {repo!r})
import langslice
from tests.allen_slab import allen_slab
from tests.slab_job import POSITIONS

with langslice.open_job({folder!r}, atlas_loader=allen_slab) as job:
    placed = job.write([job.section(name).placed_at(mm) for name, mm in POSITIONS.items()])
    assert placed.ok, placed
    turned = job.write([job.section(name).adjusted(rotate_deg=1.0) for name in POSITIONS])
    assert turned.ok, turned
    print("registered", len(turned.written))
"""


def the_agent_holds(images: Path) -> tuple[Job, dict[str, Any]]:
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform"],
        atlas_loader=lambda _name: AllenSlab(),
    ) as made:
        folder = Path(made.folder)
    job = create(read_spec(folder), folder=folder, atlas_loader=lambda _name: AllenSlab()).job
    box = build_tools(job, max_view_edge=view_edge_limit(""))
    return job, {tool.__name__: tool for tool in agent_tools(box)}


def test_the_agent_is_given_a_way_to_write_and_a_way_to_submit(images: Path) -> None:
    job, tools = the_agent_holds(images)
    try:
        assert {"look", "status", "submit", "python"} <= set(tools)
    finally:
        job.close()


def test_the_agent_registers_and_submits_with_only_the_tools_it_is_given(images: Path) -> None:
    job, tools = the_agent_holds(images)
    try:
        repo = str(Path(__file__).resolve().parents[2])
        script = WRITES_THE_REGISTRATION.format(repo=repo, folder=str(job.folder))
        ran = tools["python"](script)
        assert ran["exit"] == 0, ran["output"]
        assert ran["output"].strip().endswith("registered 3"), ran["output"]
        rows = {row["id"]: row for row in tools["status"]()["rows"]}
        assert {name: row["position_mm"] for name, row in rows.items()} == POSITIONS
        done = tools["submit"](summary="Registered by script.", notes=[], interval_breaks=[])
        assert done["status"] == "ok", done
        assert job.state.submitted
    finally:
        job.close()


def test_submit_ends_the_run_whatever_it_holds(images: Path) -> None:
    job, tools = the_agent_holds(images)
    try:
        done = tools["submit"](summary="Nothing written yet.", notes=[], interval_breaks=[])
        assert done["status"] == "ok", done
        assert job.state.submitted
    finally:
        job.close()


def test_a_job_made_with_the_retired_gate_settings_still_opens(images: Path) -> None:
    from langslice.job.settings.spec import JobSpec

    job, _tools = the_agent_holds(images)
    try:
        old = job.spec.to_dict()
    finally:
        job.close()
    old.setdefault("position", {})["strict_interval"] = True
    old.setdefault("nonlinear", {})["require_deformation"] = True
    kept = JobSpec.from_dict(old).to_dict()
    assert "strict_interval" not in kept.get("position", {})
    assert "require_deformation" not in kept.get("nonlinear", {})
