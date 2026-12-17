"""The tools a job has."""

from __future__ import annotations

from dataclasses import dataclass

from langslice.core.tool_kinds import GROUPS as GROUPS
from langslice.core.tool_kinds import Group, Kind


@dataclass(frozen=True)
class ToolDef:
    """One tool: its name, read or write, and its task group.

    A ``long`` tool computes outside the job's write lock and takes it only to apply, re-checking
    each section's inputs (``langslice.job.stale``); every other tool runs whole under the lock. A
    ``scripting`` tool is offered to a script or a coding agent, never to a model.
    """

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


def enabled(*, scripting: bool = False) -> list[str]:
    """The tools every run has, in :data:`TOOLS` order; the scripting tools only with *scripting*
    (the agent CLI's and the library's toolbox)."""
    return [name for name, tool in TOOLS.items() if scripting or not tool.scripting]
