"""The tools a job has.

One :class:`ToolDef` per agent tool (the verbs of
:data:`langslice.toolbox.catalog.VERBS`, which binds each to its operation):
whether it writes, its group, whether a call is long, whether only a script
calls it, and what it writes. Every door is built from this list, and every
run has every tool: what the person wants left alone reaches the agent as an
instruction in the job statement.

The registration engines are no tools: a script calls them
(``langslice.engines``) and writes what they propose.
"""

from __future__ import annotations

from dataclasses import dataclass

from langslice.core.tool_kinds import GROUPS as GROUPS
from langslice.core.tool_kinds import Group, Kind

PROPERTIES: tuple[str, ...] = (
    "position",
    "angles",
    "orientation",
    "affine",
    "deformation",
    "damage",
)
"""The properties of a section a write sets: its position along the slicing axis,
its plane's cutting angles, its flip and quarter turn, its in-plane transform,
its deformation, and the atlas regions marked damaged."""


@dataclass(frozen=True)
class ToolDef:
    """One tool (see the module text)."""

    name: str
    kind: Kind
    group: Group
    long: bool = False
    scripting: bool = False
    writes: tuple[str, ...] = ()


TOOLS: dict[str, ToolDef] = {
    tool.name: tool
    for tool in (
        ToolDef("look", "read", "Common"),
        ToolDef("zoom", "read", "Common"),
        ToolDef("make_image", "write", "Common", long=True),
        ToolDef("status", "read", "Common"),
        ToolDef("machine", "read", "Common"),
        ToolDef("review_comments", "read", "Common"),
        ToolDef("mark_damage", "write", "Common", writes=("damage",)),
        ToolDef(
            "set_landmarks",
            "write",
            "Nonlinear",
            writes=("deformation",),
        ),
        ToolDef(
            "landmark_triangulation",
            "write",
            "Nonlinear",
            writes=("deformation",),
        ),
        ToolDef("submit", "write", "Common"),
        ToolDef("export_maps", "read", "Common", scripting=True, long=True),
    )
}
