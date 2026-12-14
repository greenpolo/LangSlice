"""The laws of a job's settings that past fixes restored, for every job.

A job is its tasks and the facts it is given. Each test draws those freely
and names the fix whose bug it would have caught, or the decision it holds.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from langslice import plugin_api
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tool_table import TOOLS
from langslice.toolbox.catalog import enabled, verbs_for
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.descriptions.render import declaration

TASKS = ("position", "transform", "nonlinear")
DOORS = ("mcp", "cli")
MANY = settings(max_examples=60, deadline=None)

task_lists = st.lists(st.sampled_from(TASKS), min_size=1, max_size=3, unique=True)
fact_lists = st.lists(st.text(min_size=1, max_size=20).filter(str.strip), max_size=3)


def made(tasks: list[str], facts: list[str]) -> JobSpec:
    """The job of these settings."""
    assert plugin_api.ToolsOn is not None
    return JobSpec(image_folder=".", atlas="allen_mouse_25um", tasks=tasks, facts=facts)


@MANY
@given(task_lists, fact_lists)
def test_a_job_is_settled_alike_however_it_is_made(tasks: list[str], facts: list[str]) -> None:
    """8aea83fd: the constructor, validation and a saved job read back all
    give one job, and settling it again changes nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = made(tasks, facts)
        given_settings: dict[str, Any] = {
            "image_folder": ".",
            "atlas": "allen_mouse_25um",
            "tasks": tasks,
            "facts": facts,
        }
        assert JobSpec.model_validate(given_settings) == spec
        assert JobSpec.model_validate({**given_settings, "tasks": tasks[::-1]}).active_tasks == (
            spec.active_tasks
        )
        saved = spec.model_dump()
        assert JobSpec.model_validate(saved) == spec
        assert JobSpec.model_validate(saved).model_dump() == saved


@MANY
@given(task_lists)
def test_every_run_has_every_tool(tasks: list[str]) -> None:
    """24b396d8 and b2432c75: one answer to which tools a job has, and
    restrictions are instructions: whatever the tasks, a door builds every
    tool and the texts are worded for every tool."""
    spec = made(tasks, [])
    built = set(enabled(spec, scripting=True))
    assert built == set(TOOLS)
    assert built == {name for name in verbs_for(spec) if spec.tools_on.has(name)}


@MANY
@given(task_lists, st.sampled_from(DOORS))
def test_no_tool_text_names_a_tool_the_door_lacks(tasks: list[str], door: str) -> None:
    """c26bb202 and 8d105790: no sentence an agent reads names a tool its
    door does not build. A tool whose name is an everyday word (``note``) is
    left out, since the word alone names no tool."""
    spec = made(tasks, [])
    facts = DescriptionFacts.from_spec(spec, auto=True, door=door)
    built = enabled(spec, scripting=door == "cli")
    lacking = [name for name in verbs_for(spec) if name not in built and "_" in name]
    for name in built:
        text = declaration(name, facts).doc
        named = [other for other in lacking if re.search(rf"\b{other}\b", text)]
        assert not named, (name, named)


def test_the_full_set_of_tasks_is_a_job_and_settles_to_itself() -> None:
    """8aea83fd: every task asked at once is a job whose tasks are all on."""
    assert made(list(TASKS), []).active_tasks == list(TASKS)
