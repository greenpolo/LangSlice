"""The built-in agent is given a way to write positions and transforms and a way to submit,
and a run that uses only the tools it is given reaches a submitted job: nothing about the
door stops it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import langslice
from langslice.agent.engine import agent_tools, build_context
from langslice.core.refusal import RefusalCode
from langslice.job.job import Job
from langslice.toolbox.build import build_tools
from langslice.toolbox.jobs import close_job, read_spec
from tests.deformable_synthetic import SyntheticAtlas
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS

WRITES_THE_REGISTRATION = """
import sys
sys.path.insert(0, {repo!r})
import langslice
from tests.synthetic_job import POSITIONS, synthetic_atlas

with langslice.open_job({folder!r}, atlas_loader=synthetic_atlas) as job:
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
        atlas_loader=lambda _name: SyntheticAtlas(),
    ) as made:
        folder = Path(made.folder)
    spec = read_spec(folder)
    context = build_context(spec, job_folder=folder, atlas_loader=lambda _name: SyntheticAtlas())
    job = Job.open(spec, context, folder=context.job_folder, results_path=context.results_path)
    box = build_tools(job.state, context, job.spec, job=job)
    return job, {tool.__name__: tool for tool in agent_tools(box)}


def test_the_agent_is_given_a_way_to_write_and_a_way_to_submit(images: Path) -> None:
    job, tools = the_agent_holds(images)
    try:
        assert {"look", "status", "submit", "python"} <= set(tools)
    finally:
        close_job(job)


def test_the_agent_registers_and_submits_with_only_the_tools_it_is_given(images: Path) -> None:
    job, tools = the_agent_holds(images)
    try:
        refused = tools["submit"](summary="Too early.", notes=[], interval_breaks=[])
        assert refused["error"] == RefusalCode.GATE_REFUSED
        assert refused["missing_ids"] == list(POSITIONS)
        assert not job.state.submitted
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
        close_job(job)
