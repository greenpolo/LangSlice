"""Invariants of the tool table, proved by going through every case.

The table, the tasks, the freezable properties and the refusal codes are
finite, so each invariant below is checked on every combination there is
(or, for the code scan, on every call in the package). Proof level:
exhaustive over the stated domain.
"""

from __future__ import annotations

import ast
import itertools
import re
from collections.abc import Iterator
from pathlib import Path

from langslice import plugin_api
from langslice.core.refusal import RefusalCode
from langslice.job.settings import frozen, labels
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tool_table import TOOLS
from langslice.tools.catalog import enabled, verbs_for
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.descriptions.render import declaration

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "langslice"
TASKS = ("position", "transform", "nonlinear")
FORWARDED_CODES = {
    "code",
    "str(code)",
    "refusal.code",
    "frozen.code",
    "str(self.error)",
    "str(payload.get('error'))",
}
RAISERS = {"Refused", "ToolError"}


def subsets(names: tuple[str, ...], least: int = 0) -> Iterator[list[str]]:
    for size in range(least, len(names) + 1):
        for chosen in itertools.combinations(names, size):
            yield list(chosen)


def every_job() -> Iterator[JobSpec]:
    """Every choice of tasks, with each tool switched off alone and each
    tool that starts off switched on alone; a choice the settings refuse is
    no job."""
    assert plugin_api.ToolsOn is not None
    can_be_off = [name for name, tool in TOOLS.items() if not tool.essential]
    starts_off = [name for name, tool in TOOLS.items() if tool.default_off and not tool.image_model]
    for tasks in subsets(TASKS, least=1):
        switches = [{}, *({"disabled": [name]} for name in can_be_off)]
        switches += [{"enabled": [name]} for name in starts_off]
        for switch in switches:
            try:
                yield JobSpec(image_folder=".", atlas="allen_mouse_25um", tasks=tasks, **switch)
            except ValueError:
                continue


def test_every_door_builds_the_tools_the_texts_are_worded_for() -> None:
    """Invariant: the tools a door builds, the tools the texts call on and
    the tools the job leaves on are one set; a disabled tool and a tool
    whose tasks are all off are in none; an essential tool is in all."""
    jobs = 0
    for spec in every_job():
        jobs += 1
        built = set(enabled(spec, scripting=True))
        assert built == {name for name in verbs_for(spec) if spec.tools_on.has(name)}
        assert not built & set(spec.disabled)
        assert {name for name, tool in TOOLS.items() if tool.essential} <= built
        for name in set(enabled(spec)) ^ built:
            assert TOOLS[name].scripting
        for name in built:
            served = set(TOOLS[name].tasks) - {"angles"}
            assert not served or served & {task for task in TASKS if spec.has(task)}, name
    assert jobs > 100


def test_no_tool_text_names_a_tool_its_job_lacks() -> None:
    """Invariant: no declaration a model reads names a tool the job lacks
    (a tool whose name is an everyday word, such as ``note``, is left out:
    the word alone names no tool)."""
    for spec in every_job():
        has = enabled(spec, scripting=True)
        lacking = [name for name in verbs_for(spec) if name not in has and "_" in name]
        for door in ("mcp", "cli"):
            facts = DescriptionFacts.from_spec(spec, auto=True, door=door)
            for name in enabled(spec, scripting=door == "cli", image_model=False):
                text = declaration(name, facts).doc
                named = [other for other in lacking if re.search(rf"\b{other}\b", text)]
                assert not named, (spec.tasks, spec.disabled, name, named)


def test_a_tool_left_on_can_always_write_something() -> None:
    """Invariant: for every set of properties frozen on every section and
    every choice of tasks, a task is on exactly when one of its properties
    is free, and a tool is offered only when one of its writes is free."""
    cases = 0
    for tasks in subsets(TASKS, least=1):
        for held in subsets(tuple(name for name in frozen.PROPERTIES if name != "position")):
            spec = JobSpec(
                image_folder=".", atlas="allen_mouse_25um", tasks=tasks, frozen={"*": held}
            )
            cases += 1
            for task in TASKS:
                free = set(frozen.TASK_PROPERTIES[task]) - set(held)
                assert spec.has(task) is (task in tasks and bool(free))
            on = [task for task in TASKS if spec.has(task)]
            fixed = set(held) | set(
                frozen.derived(
                    on, angles_free=bool(spec.has("transform") and spec.transform.angles)
                )
            )
            for name in enabled(spec, scripting=True):
                writes = set(TOOLS[name].writes)
                assert not writes or writes - fixed, (tasks, held, name)
    assert cases == 7 * 32


def test_every_tool_is_declared_everywhere_once() -> None:
    """Invariant: the table is the one list of tools: each has its label,
    its declaration and its operation, and nothing else has one."""
    assert set(labels.TOOL_LABELS) == set(TOOLS)
    assert set(verbs_for(None)) == set(TOOLS)
    for name in TOOLS:
        assert declaration(name).doc.strip(), name
    for name, tool in TOOLS.items():
        assert set(tool.writes) <= set(frozen.PROPERTIES), name
        assert tool.kind == "write" or not tool.writes, name


def refusals_raised() -> Iterator[tuple[str, int, str]]:
    for path in PACKAGE.rglob("*.py"):
        if "_vendor" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            called = node.func
            name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", "")
            if name in RAISERS:
                where = path.relative_to(REPO).as_posix()
                yield where, node.lineno, ast.unparse(node.args[0])


def test_every_refusal_of_the_package_carries_one_of_the_twelve_codes() -> None:
    """Invariant: every refusal LangSlice itself makes names a member of
    ``RefusalCode`` or passes on the code of a refusal it was handed; none
    is made from a text of its own. (A plugin of the user's may give its own
    code, as the plugin guide says.)"""
    assert len(RefusalCode) == 12
    members = {f"RefusalCode.{code.name}" for code in RefusalCode}
    strangers = [
        f"{where}:{line} {code}"
        for where, line, code in refusals_raised()
        if code not in members and code not in FORWARDED_CODES
    ]
    assert not strangers, "\n".join(strangers)
    used = {code for _, _, code in refusals_raised()} & members
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in PACKAGE.rglob("*.py")
        if "_vendor" not in path.parts
    )
    unused = [member for member in members - used if text.count(member) == 0]
    assert not unused, unused
