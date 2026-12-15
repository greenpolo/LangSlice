"""The tools a job has."""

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
