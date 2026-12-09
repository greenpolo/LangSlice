"""A job's ``tools_on`` says a tool is off when the run does not have it at
all, so no reply worded from it names a tool its tasks leave out."""

from __future__ import annotations

from langslice import plugin_api
from langslice.job.settings.spec import JobSpec


def test_a_tool_of_a_task_that_is_off_is_off() -> None:
    spec = JobSpec(image_folder=".", tasks=["transform"])
    on = spec.tools_on
    assert isinstance(on, plugin_api.ToolsOn)
    assert on.has("elastix_affine")
    assert not on.has("fireants_syn")
    assert not on.has("position_sections")
