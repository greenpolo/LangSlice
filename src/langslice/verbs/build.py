"""The toolbox of one run: the tools its spec switches on, built over its job.

:func:`build_tools` gathers each tool's body over one
:class:`~langslice.job.run.Run` (``<tool>_tool``, one module per tool that
takes the run first, :data:`TOOL_BODIES`) and makes each
one a tool of the pipeline every call goes through
(:mod:`langslice.verbs.pipeline`).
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
from langslice.job.job import Job
from langslice.job.run import Run
from langslice.verbs import (
    export_maps,
    landmark_triangulation,
    look,
    machine,
    make_image,
    mark_damage,
    review_comments,
    set_landmarks,
    status,
    submit,
    zoom,
)
from langslice.verbs.catalog import VERBS, enabled
from langslice.verbs.descriptions.description import DescriptionFacts
from langslice.verbs.events import EventLog
from langslice.verbs.pipeline import ToolBox, declared_tool

TOOL_BODIES: dict[str, Callable[..., object]] = {
    "look": look.look_tool,
    "zoom": zoom.zoom_tool,
    "make_image": make_image.make_image_tool,
    "status": status.status_tool,
    "machine": machine.machine_tool,
    "review_comments": review_comments.review_comments_tool,
    "mark_damage": mark_damage.mark_damage_tool,
    "submit": submit.submit_tool,
    "set_landmarks": set_landmarks.set_landmarks_tool,
    "landmark_triangulation": landmark_triangulation.landmark_triangulation_tool,
    "export_maps": export_maps.export_maps_tool,
}


def build_tools(
    job: Job,
    *,
    max_view_edge: int,
    level: str | None = None,
    scripting: bool = False,
    door: str = "agent",
    only: Collection[str] | None = None,
) -> ToolBox:
    """Build the tools *job*'s spec switches on, closed over its state.

    Which tools, in which order, is the registry's
    (:func:`langslice.verbs.catalog.enabled`); each tool's name, arguments and
    description are its declaration
    (:func:`langslice.verbs.descriptions.render.declare`); each tool's body is
    in its module (:data:`TOOL_BODIES`). *job* is open with its workspace
    (:mod:`langslice.verbs.jobs`).
    *max_view_edge* is the largest picture the door's model takes. *level* is
    the picture-size level the tools work at (None: the run's
    ``image_resolution``; the CLI passes "auto": its caller sizes every
    picture). *scripting* adds the verbs only scripts get (``Verb.scripting``:
    ``export_maps``), for the CLI and the library. *door* is who reads the
    declarations and the one the job folder's ``logs/events.jsonl`` names for
    every call (``agent``, ``mcp``, ``cli``, ``library``). *only* names the tools to
    build of those the run has (None: all of them; MCP builds the ones it
    serves).

    Every call of every tool goes through the pipeline's steps
    (:data:`langslice.verbs.pipeline.TOOL_STEPS`); its events go to the job
    folder's ``logs/events.jsonl``.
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
        door=door,
        observers=(EventLog(job, door),),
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
