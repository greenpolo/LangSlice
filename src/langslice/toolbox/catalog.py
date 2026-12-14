"""Every tool and the operation it calls: the one list the doors are built from.

One :class:`Verb` per agent tool (:func:`langslice.toolbox.build.build_tools`
builds these names; the module refuses to load when its operations and the
tool table name different tools): the
operation the tool body calls, whether it writes, and the task group a host
shows it under. What else is known of a tool (its group, whether its calls
are long, what it writes) is the job's tool table,
:data:`langslice.job.settings.tool_table.TOOLS`, which this one binds to the
operations.
Every run has every tool whatever its tasks: what the person wants left
alone reaches the agent as an instruction in the job statement.

Every door is generated from this list: the agent tools and the MCP tools
(``build_tools`` builds the verbs :func:`enabled` names for the run, in this
order, each one declared by :mod:`langslice.tools.descriptions.render`), the
agent CLI (``langslice job FOLDER schema``, and the four tools it runs:
``status``, ``machine``, ``review-comments``, ``export-maps``), the library's job methods
and the job folder's reference card.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langslice.engines._landmarks import tool as landmark_tool
from langslice.job.settings.tool_table import TOOLS
from langslice.tools.bookkeeping import exports, submit
from langslice.tools.changing import (
    damage,
    images,
)
from langslice.tools.landmarking import landmarks
from langslice.tools.looking import look, machine, review, status, zoom
from langslice.tools.pipeline import Verb

__all__ = ["VERBS", "enabled"]


_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "look": look.look_pictures,
    "zoom": zoom.zoom_picture,
    "make_image": images.make_section_image,
    "status": status.stack_status,
    "machine": machine.machine_state,
    "review_comments": review.review_pictures,
    "mark_damage": damage.mark_damage,
    "set_landmarks": landmarks.set_landmarks,
    "landmark_triangulation": landmark_tool.landmark_triangulation,
    "submit": submit.submit,
    "export_maps": exports.export_maps,
}

if set(_FUNCTIONS) != set(TOOLS):
    raise RuntimeError(
        "the registry and the tool table name different tools: "
        f"{sorted(set(_FUNCTIONS) ^ set(TOOLS))}"
    )

VERBS: dict[str, Verb] = {
    name: Verb(name, _FUNCTIONS[name], tool.kind, tool.group, tool) for name, tool in TOOLS.items()
}


def enabled(*, scripting: bool = False) -> list[str]:
    """The verbs every run has, in :data:`VERBS` order: the tools every door
    builds. The scripting verbs (``Verb.scripting``) only with *scripting*: the
    agent CLI's and the library's toolbox, never the agent tools or MCP."""
    return [name for name, tool in TOOLS.items() if scripting or not tool.scripting]
