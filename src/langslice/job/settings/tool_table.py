"""The tools a job has.

One :class:`ToolDef` per agent tool (the verbs of
:data:`langslice.toolbox.catalog.VERBS`):
whether it writes, its group, whether a call is long and whether only a
script calls it. Every door is built from this list, and every
run has every tool: what the person wants left alone reaches the agent as an
instruction in the job statement.

The registration engines are no tools: a script calls them
(``langslice.engines``) and writes what they propose.
"""

from __future__ import annotations

from dataclasses import dataclass

from langslice.core.tool_kinds import GROUPS as GROUPS
from langslice.core.tool_kinds import Group, Kind


@dataclass(frozen=True)
class ToolDef:
    """One tool (see the module text)."""

    name: str
    kind: Kind
    group: Group
    long: bool = False
    scripting: bool = False


TOOLS: dict[str, ToolDef] = {
    tool.name: tool
    for tool in (
        ToolDef("look", "read", "Common"),
        ToolDef("zoom", "read", "Common"),
        ToolDef("make_image", "write", "Common", long=True),
        ToolDef("status", "read", "Common"),
        ToolDef("machine", "read", "Common"),
        ToolDef("review_comments", "read", "Common"),
        ToolDef("mark_damage", "write", "Common"),
        ToolDef("set_landmarks", "write", "Nonlinear"),
        ToolDef("landmark_triangulation", "write", "Nonlinear"),
        ToolDef("submit", "write", "Common"),
        ToolDef("export_maps", "read", "Common", scripting=True, long=True),
    )
}
