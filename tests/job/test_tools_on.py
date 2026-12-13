"""A job's ``tools_on`` says a tool is off when the run does not have it at
all, so no reply worded from it names a tool its tasks leave out."""

from __future__ import annotations

from langslice import plugin_api
from langslice.job.settings.spec import JobSpec


def test_a_tool_of_a_task_that_is_off_is_off() -> None:
    spec = JobSpec(image_folder=".", tasks=["transform"])
    on = spec.tools_on
    assert isinstance(on, plugin_api.ToolsOn)
    assert on.has("look")
    assert not on.has("landmark_triangulation")


def test_a_tool_of_a_task_that_is_on_is_on_unless_it_is_disabled() -> None:
    every = JobSpec(image_folder=".", tasks=["position", "transform", "nonlinear"])
    assert every.tools_on.has("landmark_triangulation")
    assert every.tools_on.has("look")
    quiet = JobSpec(
        image_folder=".",
        tasks=["position", "transform", "nonlinear"],
        disabled=["zoom"],
    )
    assert not quiet.tools_on.has("zoom")
    assert quiet.tools_on.has("look")
    assert quiet.tools_on.say("look", "yes", "no") == "yes"
    assert quiet.tools_on.say("zoom", "yes", "no") == "no"
