"""Invariants of the tool table, proved by going through every case.

The table is finite, so each invariant below is checked on every entry.
"""

from __future__ import annotations

import re

from langslice.gui import labels
from langslice.verbs.tools import SERVED, TOOLS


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
