"""Every tool and the operation it calls: the one list the doors are built from.

One :class:`Verb` per agent tool (:func:`langslice.toolbox.build.build_tools`
builds these names; the module refuses to load when its operations and the
tool table name different tools): the
operation the tool body calls, whether it writes, and the task group a host
shows it under. What of a tool a spec can switch (its task, its options, what
it needs, whether it can be disabled) is the job's tool table,
:data:`langslice.job.settings.tool_table.TOOLS`, which this one binds to the
operations.
``Common`` tools are on in every run whatever the tasks (``mark_damage``
unless the job disables it); the others come with their task: Positioning
(``position``, or the stack's cutting angles left to the agent,
``transform.angles``), Linear (``transform``) or Nonlinear (``nonlinear``),
the user-facing task names. A task that is off removes its tools, and a
job's ``disabled`` list (:attr:`langslice.job.settings.spec.JobSpec.disabled`)
removes single tools on top.

Every door is generated from this list: the agent tools and the MCP tools
(``build_tools`` builds the verbs :func:`enabled` names for the run, in this
order, each one declared by :mod:`langslice.tools.descriptions.render`), the
agent CLI (``langslice job FOLDER schema``, and the four tools it runs:
``status``, ``machine``, ``review-comments``, ``export-maps``), the library's job methods
and the job folder's reference card.

:func:`verbs_for` is the per-spec view (:data:`VERBS`, then one
:class:`Verb` per tool the job's ``plugins`` add,
``docs/developers/plugins.md``, whose function is its handler).
:data:`VERBS` holds the tools whose operation is here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langslice.engines._landmarks import tool as landmark_tool
from langslice.job.settings.tool_table import (
    TOOLS,
    tools_for,
)
from langslice.tools.bookkeeping import exports, submit
from langslice.tools.changing import (
    damage,
    images,
)
from langslice.tools.landmarking import landmarks
from langslice.tools.looking import look, machine, review, status, zoom
from langslice.tools.pipeline import Verb

__all__ = ["VERBS", "enabled", "verbs_for"]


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


def verbs_for(spec: Any = None) -> dict[str, Verb]:
    """Every verb a job of *spec* can have: :data:`VERBS`, then one verb per
    tool of the plugins its ``plugins`` name (each loaded when not yet)."""
    from langslice.job import plugins

    return {
        **VERBS,
        **{
            name: Verb(
                name,
                tool.handler,
                tool.kind,
                tool.group,
                plugins.tool_def(tool),
                limits=dict(tool.limits),
            )
            for name, (_plugin, tool) in plugins.tool_specs(spec).items()
        },
    }


def enabled(spec: Any, *, scripting: bool = False) -> list[str]:
    """The verbs a run of *spec*
    (a :class:`~langslice.job.settings.spec.JobSpec`) has, in :data:`VERBS`
    order: the tools every door builds for it: those
    its tasks give, less the ones its ``disabled`` list names. The scripting
    verbs (``Verb.scripting``) only with *scripting*: the agent
    CLI's and the library's toolbox, never the agent tools or MCP."""
    return [
        name
        for name, tool in tools_for(spec).items()
        if tool.is_on(spec) and (scripting or not tool.scripting)
    ]
