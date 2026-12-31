"""Invariants of the tool table, proved by going through every case.

The table, the tasks and the refusal codes are
finite, so each invariant below is checked on every combination there is
(or, for the code scan, on every call in the package). Proof level:
exhaustive over the stated domain.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from langslice.core.refusal import RefusalCode
from langslice.gui import labels
from langslice.verbs.tools import SERVED, TOOLS

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "langslice"
FORWARDED_CODES = {
    "code",
    "str(code)",
    "refusal.code",
    "str(self.error)",
    "str(payload.get('error'))",
}
RAISERS = {"RefusedError"}


def test_the_mcp_door_serves_only_tools_that_write_nothing() -> None:
    """Invariant: MCP is the reading door; every write is a script's."""
    assert all(not TOOLS[name].writes for name in SERVED)


def test_no_served_description_names_a_tool_the_door_lacks() -> None:
    """Invariant: no description MCP sends names a writing tool as if MCP served it, except as
    a method of ``job``."""
    lacking = [name for name in TOOLS if name not in SERVED]
    for name in SERVED:
        text = TOOLS[name].doc
        named = [other for other in lacking if re.search(rf"(?<!job\.)\b{other}\b", text)]
        assert not named, (name, named)


def test_every_tool_is_declared_everywhere_once() -> None:
    """Invariant: the table is the one list of tools: each has its label and its description,
    and nothing else has one."""
    assert set(labels.TOOL_LABELS) == set(TOOLS)
    for name, tool in TOOLS.items():
        assert tool.doc.strip() and tool.summary, name


def refusals_raised() -> Iterator[tuple[str, int, str]]:
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            called = node.func
            name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", "")
            if name in RAISERS:
                where = path.relative_to(REPO).as_posix()
                yield where, node.lineno, ast.unparse(node.args[0])


def test_every_refusal_of_the_package_carries_one_of_the_eight_codes() -> None:
    """Invariant: every refusal LangSlice itself makes names a member of
    ``RefusalCode`` or passes on the code of a refusal it was handed; none
    is made from a text of its own."""
    assert len(RefusalCode) == 8
    members = {f"RefusalCode.{code.name}" for code in RefusalCode}
    strangers = [
        f"{where}:{line} {code}"
        for where, line, code in refusals_raised()
        if code not in members and code not in FORWARDED_CODES
    ]
    assert not strangers, "\n".join(strangers)
    used = {code for _, _, code in refusals_raised()} & members
    text = "\n".join(path.read_text(encoding="utf-8") for path in PACKAGE.rglob("*.py"))
    unused = [member for member in members - used if text.count(member) == 0]
    assert not unused, unused
