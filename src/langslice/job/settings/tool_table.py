"""The tools a job has.

One :class:`ToolDef` per agent tool (the verbs of
:data:`langslice.toolbox.catalog.VERBS`, which binds each to its operation):
whether it writes, its group, whether a call is long, whether only a script
calls it, and what it writes. Every door is built from this list, and every
run has every tool: what the person wants left alone reaches the agent as an
instruction in the job statement. The text a tool appears in is built for the
job's tools (:class:`langslice.job.settings.tools_on.ToolsOn`).

The registration engines are no tools: a script calls them
(``langslice.engines``) and writes what they propose.

A job that loads tools of the user's own (``JobSpec.plugins``,
:mod:`langslice.job.plugins`) has them beside these: :func:`tools_for`
is the per-spec view (:data:`TOOLS` plus those tools).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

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

    def is_on(self, spec: Any) -> bool:
        """Whether a run of *spec* has this tool: every tool but a plugin's
        that its atlas or plane does not fit."""
        return spec.tools_on.has(self.name)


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


def tools_for(spec: Any = None) -> Mapping[str, ToolDef]:
    """The tools a job of *spec* can have: :data:`TOOLS`, then the tools of the
    tools its ``plugins`` add (:mod:`langslice.job.plugins`; loaded when not
    yet, ``PluginError`` -- a ``ValueError`` -- when one cannot be). Without
    any, :data:`TOOLS` itself."""
    if not getattr(spec, "plugins", None):
        return TOOLS
    from langslice.job import plugins

    return {**TOOLS, **plugins.tool_defs(spec)}
