"""Invariants of the tool table, proved by going through every case.

The table, the tasks and the refusal codes are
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
from langslice.gui import labels
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tool_table import PROPERTIES, TOOLS
from langslice.toolbox.catalog import enabled, verbs_for
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.descriptions.render import declaration

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "langslice"
TASKS = ("position", "transform", "nonlinear")
FORWARDED_CODES = {
    "code",
    "str(code)",
    "refusal.code",
    "str(self.error)",
    "str(payload.get('error'))",
}
RAISERS = {"RefusedError"}


def subsets(names: tuple[str, ...], least: int = 0) -> Iterator[list[str]]:
    for size in range(least, len(names) + 1):
        for chosen in itertools.combinations(names, size):
            yield list(chosen)


def every_job() -> Iterator[JobSpec]:
    """Every choice of tasks."""
    assert plugin_api.ToolsOn is not None
    for tasks in subsets(TASKS, least=1):
        yield JobSpec(image_folder=".", atlas="allen_mouse_25um", tasks=tasks)


def test_every_run_has_every_tool() -> None:
    """Invariant: restrictions are instructions, so every choice of tasks
    builds every tool, and the texts are worded for exactly those."""
    for spec in every_job():
        built = set(enabled(spec, scripting=True))
        assert built == set(TOOLS) == {n for n in verbs_for(spec) if spec.tools_on.has(n)}
        for name in set(enabled(spec)) ^ built:
            assert TOOLS[name].scripting


def test_no_tool_text_names_a_tool_its_door_lacks() -> None:
    """Invariant: no declaration a model reads names a tool its door does
    not build (a tool whose name is an everyday word, such as ``note``, is
    left out: the word alone names no tool)."""
    for spec in every_job():
        for door in ("mcp", "cli"):
            facts = DescriptionFacts.from_spec(spec, auto=True, door=door)
            built = enabled(spec, scripting=door == "cli")
            lacking = [name for name in verbs_for(spec) if name not in built and "_" in name]
            for name in built:
                text = declaration(name, facts).doc
                named = [other for other in lacking if re.search(rf"\b{other}\b", text)]
                assert not named, (spec.tasks, name, named)


def test_every_tool_is_declared_everywhere_once() -> None:
    """Invariant: the table is the one list of tools: each has its label,
    its declaration and its operation, and nothing else has one."""
    assert set(labels.TOOL_LABELS) == set(TOOLS)
    assert set(verbs_for(None)) == set(TOOLS)
    for name in TOOLS:
        assert declaration(name).doc.strip(), name
    for name, tool in TOOLS.items():
        assert set(tool.writes) <= set(PROPERTIES), name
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


def test_every_refusal_of_the_package_carries_one_of_the_eleven_codes() -> None:
    """Invariant: every refusal LangSlice itself makes names a member of
    ``RefusalCode`` or passes on the code of a refusal it was handed; none
    is made from a text of its own. (A plugin of the user's may give its own
    code, as the plugin guide says.)"""
    assert len(RefusalCode) == 11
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
