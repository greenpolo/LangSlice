"""The laws of a job's settings that past fixes restored, for every job.

A job is its tasks, the tools it switches off, and what it freezes.
Each test draws those freely and names the fix whose bug it would have caught.
"""

from __future__ import annotations

import warnings
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from langslice import plugin_api
from langslice.job.settings import frozen
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tool_table import TOOLS

TASKS = ("position", "transform", "nonlinear")
CAN_BE_OFF = sorted(name for name, tool in TOOLS.items() if not tool.essential)
MANY = settings(max_examples=60, deadline=None)

task_lists = st.lists(st.sampled_from(TASKS), min_size=1, max_size=3, unique=True)
off_lists = st.lists(st.sampled_from(CAN_BE_OFF), max_size=6, unique=True)
frozen_lists = st.lists(st.sampled_from(frozen.PROPERTIES), max_size=6)


def made(tasks: list[str], off: list[str]) -> JobSpec | None:
    """The job of these settings, or None where the settings contradict
    themselves and are refused."""
    assert plugin_api.ToolsOn is not None
    try:
        return JobSpec(
            image_folder=".",
            atlas="allen_mouse_25um",
            tasks=tasks,
            disabled=off,
        )
    except ValueError:
        return None


@MANY
@given(task_lists, off_lists)
def test_a_job_is_settled_alike_however_it_is_made(tasks: list[str], off: list[str]) -> None:
    """8aea83fd: a tool named twice or with stray blanks is one tool, tasks
    named in another order are the same tasks, a saved job reads back as the
    same job, and settling it again changes nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = made(tasks, off)
        if spec is None:
            return
        given_settings: dict[str, Any] = {
            "image_folder": ".",
            "atlas": "allen_mouse_25um",
            "tasks": tasks,
            "disabled": off,
        }
        assert JobSpec.model_validate({**given_settings, "disabled": off + off}) == spec
        padded = [f" {name} " for name in off]
        assert JobSpec.model_validate({**given_settings, "disabled": padded}) == spec
        assert JobSpec.model_validate({**given_settings, "tasks": tasks[::-1]}).active_tasks == (
            spec.active_tasks
        )
        saved = spec.model_dump()
        assert JobSpec.model_validate(saved) == spec
        assert JobSpec.model_validate(saved).model_dump() == saved


def test_the_full_set_of_tasks_is_a_job_and_settles_to_itself() -> None:
    """8aea83fd: the properties above skip the settings that contradict
    themselves; these ones do not."""
    spec = made(list(TASKS), [])
    assert spec is not None
    assert spec.active_tasks == list(TASKS)
    assert spec.disabled == []


@given(st.dictionaries(st.sampled_from(["*", "a.png", "b.png"]), frozen_lists, max_size=3))
def test_a_frozen_list_has_one_spelling(value: dict[str, list[str]]) -> None:
    """192dba9d: the same freeze written in another order or twice over is
    the same freeze, and it keeps every property named, in the table's
    order."""
    once = frozen.clean(value)
    assert frozen.clean(once) == once
    assert once == {
        key: [name for name in frozen.PROPERTIES if name in names]
        for key, names in value.items()
        if names
    }
    turned = {key: list(reversed(names)) * 2 for key, names in reversed(list(value.items()))}
    assert frozen.clean(turned) == once
    for section in ("a.png", "b.png"):
        named = set(value.get(section, ())) | set(value.get("*", ()))
        assert frozen.for_section(once, section) == named
