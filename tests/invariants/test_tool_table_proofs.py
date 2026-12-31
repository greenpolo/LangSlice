"""Invariants of the tool table, proved by going through every case.

The table and the tasks are finite, so each invariant below is checked on
every combination there is (or, for the refusal scan, on every call in the
package). Proof level:
exhaustive over the stated domain.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from langslice.gui import labels
from langslice.verbs.tools import SERVED, TOOLS

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "langslice"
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


def refusals_made() -> Iterator[tuple[str, int, ast.Call]]:
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            called = node.func
            name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", "")
            if name in RAISERS:
                yield path.relative_to(REPO).as_posix(), node.lineno, node


def test_every_refusal_of_the_package_says_why_in_words() -> None:
    """Invariant: every refusal LangSlice itself makes carries a message (its first argument,
    ``message=`` or the facts of one it was handed): a refusal has no code, so its words are
    all a caller reads."""
    wordless = [
        f"{where}:{line}"
        for where, line, call in refusals_made()
        if not call.args and not any(word.arg in ("message", None) for word in call.keywords)
    ]
    assert not wordless, "\n".join(wordless)
