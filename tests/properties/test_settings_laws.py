"""The laws of a job's settings that past fixes restored, for every job.

A job is its tasks, the tools it switches off and on, and what it freezes.
Each test draws those freely and names the fix whose bug it would have caught.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from langslice import plugin_api
from langslice.job.settings import frozen
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tool_table import TOOLS
from langslice.tools.catalog import enabled, verbs_for
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.descriptions.render import declaration

TASKS = ("position", "transform", "nonlinear")
CAN_BE_OFF = sorted(name for name, tool in TOOLS.items() if not tool.essential)
STARTS_OFF = sorted(
    name for name, tool in TOOLS.items() if tool.default_off and not tool.image_model
)
DOORS = ("mcp", "cli")
MANY = settings(max_examples=60, deadline=None)

task_lists = st.lists(st.sampled_from(TASKS), min_size=1, max_size=3, unique=True)
off_lists = st.lists(st.sampled_from(CAN_BE_OFF), max_size=6, unique=True)
on_lists = st.lists(st.sampled_from(STARTS_OFF), max_size=2, unique=True)
frozen_lists = st.lists(st.sampled_from(frozen.PROPERTIES), max_size=6)


def made(tasks: list[str], off: list[str], on: list[str]) -> JobSpec | None:
    """The job of these settings, or None where the settings contradict
    themselves and are refused."""
    assert plugin_api.ToolsOn is not None
    try:
        return JobSpec(
            image_folder=".",
            atlas="allen_mouse_25um",
            tasks=tasks,
            disabled=[name for name in off if name not in on],
            enabled=on,
        )
    except ValueError:
        return None


@MANY
@given(task_lists, off_lists, on_lists)
def test_a_job_is_settled_alike_however_it_is_made(
    tasks: list[str], off: list[str], on: list[str]
) -> None:
    """8aea83fd: the constructor, validation and a saved job read back all
    give one job, and settling it again changes nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = made(tasks, off, on)
        if spec is None:
            return
        given_settings: dict[str, Any] = {
            "image_folder": ".",
            "atlas": "allen_mouse_25um",
            "tasks": tasks,
            "disabled": [name for name in off if name not in on],
            "enabled": on,
        }
        assert JobSpec.model_validate(given_settings) == spec
        saved = spec.model_dump()
        assert JobSpec.model_validate(saved) == spec
        assert JobSpec.model_validate(saved).model_dump() == saved


@MANY
@given(task_lists, off_lists, on_lists)
def test_the_tools_a_door_builds_are_the_tools_the_texts_are_worded_for(
    tasks: list[str], off: list[str], on: list[str]
) -> None:
    """24b396d8 and b2432c75: one answer to which tools a job has."""
    spec = made(tasks, off, on)
    if spec is None:
        return
    built = set(enabled(spec, scripting=True))
    worded = {name for name in verbs_for(spec) if spec.tools_on.has(name)}
    assert built == worded
    assert not built & set(spec.disabled)
    for name in built:
        served = TOOLS[name].tasks
        assert not served or served == ("angles",) or set(served) & set(spec.tasks), name


@MANY
@given(task_lists, off_lists, on_lists, st.sampled_from(DOORS))
def test_no_tool_text_names_a_tool_the_job_lacks(
    tasks: list[str], off: list[str], on: list[str], door: str
) -> None:
    """c26bb202 and 8d105790: no sentence an agent reads names a tool its job
    switches off. A tool whose name is an everyday word (``note``) is left
    out, since the word alone names no tool."""
    spec = made(tasks, off, on)
    if spec is None:
        return
    facts = DescriptionFacts.from_spec(spec, auto=True, door=door)
    built = enabled(spec, scripting=door == "cli", image_model=False)
    has = enabled(spec, scripting=True)
    lacking = [name for name in verbs_for(spec) if name not in has and "_" in name]
    for name in built:
        text = declaration(name, facts).doc
        named = [other for other in lacking if re.search(rf"\b{other}\b", text)]
        assert not named, (name, named)


@given(task_lists, st.booleans())
def test_a_task_that_is_off_freezes_what_it_would_set(tasks: list[str], angles_free: bool) -> None:
    """192dba9d: the host supplied it is one rule, whether a task is off or a
    property is frozen."""
    held = frozen.derived(tasks, angles_free=angles_free)
    for task, properties in frozen.TASK_PROPERTIES.items():
        for name in properties:
            free = task in tasks or (name == "angles" and angles_free)
            assert (name in held) is not free


@given(st.dictionaries(st.sampled_from(["*", "a.png", "b.png"]), frozen_lists, max_size=3))
def test_a_frozen_list_has_one_spelling(value: dict[str, list[str]]) -> None:
    """192dba9d: the same freeze written in another order or twice over is
    the same freeze."""
    once = frozen.clean(value)
    assert frozen.clean(once) == once
    turned = {key: list(reversed(names)) * 2 for key, names in reversed(list(value.items()))}
    assert frozen.clean(turned) == once
    for section in ("a.png", "b.png"):
        assert frozen.for_section(once, section) >= frozen.everywhere(once)


@MANY
@given(task_lists, frozen_lists)
def test_a_tool_that_could_only_write_frozen_things_is_not_offered(
    tasks: list[str], held: list[str]
) -> None:
    """192dba9d and ee62c43a: a tool whose every write is frozen on every
    section is left out, so no call can be refused whatever it is given."""
    try:
        spec = JobSpec(
            image_folder=".",
            atlas="allen_mouse_25um",
            tasks=tasks,
            frozen={"*": [name for name in held if name != "position"]},
        )
    except ValueError:
        return
    everywhere = set(frozen.everywhere(spec.frozen)) | set(
        frozen.derived(spec.tasks, angles_free=bool(spec.transform.angles))
    )
    for name in enabled(spec, scripting=True):
        writes = TOOLS[name].writes
        assert not writes or not set(writes) <= everywhere, (name, writes, sorted(everywhere))
