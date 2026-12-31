"""Invariants of the tool table, proved by going through every case.

The table is finite, so each invariant below is checked on every entry.
"""

from __future__ import annotations

import inspect
import re

from langslice.gui import labels
from langslice.verbs.events import SERVED, TOOL_NAMES, WRITING_TOOLS
from langslice.verbs.handle import JobHandle


def doc(name: str) -> str:
    return inspect.getdoc(getattr(JobHandle, name)) or ""


def test_the_mcp_door_serves_only_tools_that_write_nothing() -> None:
    """Invariant: MCP is the reading door; every write is a script's."""
    assert not set(SERVED) & WRITING_TOOLS


def test_no_served_description_names_a_tool_the_door_lacks() -> None:
    """Invariant: no description MCP sends names a writing tool as if MCP served it, except as
    a method of ``job``."""
    lacking = [name for name in TOOL_NAMES if name not in SERVED]
    for name in SERVED:
        text = doc(name)
        named = [other for other in lacking if re.search(rf"(?<!job\.)\b{other}\b", text)]
        assert not named, (name, named)


def test_every_tool_is_declared_everywhere_once() -> None:
    """Invariant: ``TOOL_NAMES`` is the one list of tools: each is a method of the job with its
    label and its description, and nothing else has a label."""
    assert set(labels.TOOL_LABELS) == set(TOOL_NAMES)
    assert WRITING_TOOLS <= set(TOOL_NAMES)
    for name in TOOL_NAMES:
        assert doc(name).strip(), name
