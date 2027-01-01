"""Invariants of the tool table, checked on every entry: ``TOOL_NAMES`` is the one list of tools,
each a documented method of the job with its window label; MCP is the reading door, so it serves
no writing tool and no description it sends names a tool it lacks except as a method of ``job``."""

from __future__ import annotations

import inspect
import re

from langslice.gui.labels import TOOL_LABELS
from langslice.verbs.events import SERVED, TOOL_NAMES, WRITING_TOOLS
from langslice.verbs.handle import JobHandle


def test_every_tool_is_declared_once_and_the_mcp_door_serves_only_reading_tools() -> None:
    assert set(TOOL_LABELS) == set(TOOL_NAMES) and set(TOOL_NAMES) >= WRITING_TOOLS
    assert all((inspect.getdoc(getattr(JobHandle, name)) or "").strip() for name in TOOL_NAMES)
    assert not set(SERVED) & WRITING_TOOLS
    lacking = [name for name in TOOL_NAMES if name not in SERVED]
    for name in SERVED:
        text = inspect.getdoc(getattr(JobHandle, name)) or ""
        assert not [other for other in lacking if re.search(rf"(?<!job\.)\b{other}\b", text)], name
