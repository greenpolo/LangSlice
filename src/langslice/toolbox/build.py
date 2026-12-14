"""The toolbox of one run: the tools its spec switches on, built over its job.

:func:`build_tools` gathers each tool's body over one
:class:`~langslice.tools.run.Run` (``<tool>_tool``, a function of the tool's
module beside its operation that takes the run first, :data:`TOOL_BODIES`;
and makes each
one a tool of the pipeline every call goes through
(:mod:`langslice.tools.pipeline`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection
from typing import Any

from langslice.core.pictures.sizes import (
    AUTO_RESOLUTION,
    MAX_IMAGES_PER_CALL,
    resolution_level,
)
from langslice.engines._landmarks import tool as landmark_tool
from langslice.job.job import Job
from langslice.toolbox.catalog import VERBS, enabled
from langslice.tools.bookkeeping import exports, submit
from langslice.tools.changing import (
    damage,
    images,
)
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.events import EventLog, LiveCallback
from langslice.tools.landmarking import landmarks
from langslice.tools.looking import look, machine, review, status, zoom
from langslice.tools.pipeline import ToolBox, declared_tool
from langslice.tools.run import Run

TOOL_BODIES: dict[str, Callable[..., object]] = {
    "look": look.look_tool,
    "zoom": zoom.zoom_tool,
    "make_image": images.make_image_tool,
    "status": status.status_tool,
    "machine": machine.machine_tool,
    "review_comments": review.review_comments_tool,
    "mark_damage": damage.mark_damage_tool,
    "submit": submit.submit_tool,
    "set_landmarks": landmarks.set_landmarks_tool,
    "landmark_triangulation": landmark_tool.landmark_triangulation_tool,
    "export_maps": exports.export_maps_tool,
}


def build_tools(
    job: Job,
    *,
    max_view_edge: int,
    on_event: LiveCallback | None = None,
    level: str | None = None,
    scripting: bool = False,
    door: str = "agent",
    event_door: str | None = None,
    only: Collection[str] | None = None,
) -> ToolBox:
    """Build the tools *job*'s spec switches on, closed over its state.

    Which tools, in which order, is the registry's
    (:func:`langslice.toolbox.catalog.enabled`); each tool's name, arguments and
    description are its declaration
    (:func:`langslice.tools.descriptions.render.declare`); each tool's body is
    in its module (:data:`TOOL_BODIES`). *job* is open with its workspace
    (:mod:`langslice.toolbox.jobs`).
    *max_view_edge* is the largest picture the door's model takes. *level* is
    the picture-size level the tools work at (None: the run's
    ``image_resolution``; the CLI passes "auto": its caller sizes every
    picture). *scripting* adds the verbs only scripts get (``Verb.scripting``:
    ``export_maps``), for the CLI and the library. *door* is who reads the
    declarations (``agent``, ``mcp``, ``cli``). *event_door*
    is the door the job folder's ``logs/events.jsonl`` names for every call
    (None: *door*; the library's is ``library``). *only* names the tools to
    build of those the run has (None: all of them; MCP builds the ones it
    serves).

    Every call of every tool goes through the pipeline's steps
    (:data:`langslice.tools.pipeline.TOOL_STEPS`); its events go to
    *on_event* and to the job folder's ``logs/events.jsonl``.
    """
    ctx = job.workspace
    if ctx is None:
        raise ValueError("build_tools: the job has no workspace")
    spec = job.spec
    job.picture_cap = None if scripting else MAX_IMAGES_PER_CALL
    level = level or resolution_level(ctx)
    variant = DescriptionFacts.from_spec(
        spec,
        auto=level == AUTO_RESOLUTION,
        door=door,
        uncapped=scripting,
        brain_scale=ctx.brain_scale,
    )
    box = ToolBox(
        job,
        variant,
        max_view_edge=max_view_edge,
        verbs=VERBS,
        door=event_door or door,
        observers=tuple(
            observer
            for observer in (on_event, EventLog(job, event_door or door))
            if observer is not None
        ),
    )
    run = Run(
        job=job,
        workspace=ctx,
        spec=spec,
        max_view_edge=box.max_view_edge,
        submission=box.submission,
        level=level,
    )
    box.run = run
    bodies: dict[str, Callable[..., Any]] = {
        name: functools.partial(body, run) for name, body in TOOL_BODIES.items()
    }
    box.tools = [
        declared_tool(name, bodies[name], box)
        for name in enabled(scripting=scripting)
        if only is None or name in only
    ]
    return box
