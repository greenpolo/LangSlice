"""A job's ``tools_on`` has every tool whatever its tasks: what the person
wants left alone reaches the agent as an instruction, never as a tool taken
away."""

from __future__ import annotations

from langslice import plugin_api
from langslice.job.settings.spec import JobSpec


def test_a_run_has_every_tool_whatever_its_tasks() -> None:
    spec = JobSpec(image_folder=".", tasks=["transform"])
    on = spec.tools_on
    assert isinstance(on, plugin_api.ToolsOn)
    assert on.has("look")
    assert on.has("landmark_triangulation")
