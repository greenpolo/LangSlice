"""The toolbox of one run: the tools its spec switches on, built over its job.

:func:`build_tools` gathers each tool's body over one
:class:`~langslice.tools.run.Run` (``<tool>_tool``, a function of the tool's
module beside its operation that takes the run first, :data:`TOOL_BODIES`;
a plugin's through :mod:`langslice.toolbox.plugin_tools`) and makes each
one a tool of the pipeline every call goes through
(:mod:`langslice.tools.pipeline`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING, Any

from langslice.core.pictures.sizes import (
    AUTO_RESOLUTION,
    MAX_IMAGES_PER_CALL,
    resolution_level,
)
from langslice.core.stack.stack import Stack
from langslice.engines._elastix import tool as elastix_tool
from langslice.engines._fireants import tool as fireants_tool
from langslice.engines._landmarks import tool as landmark_tool
from langslice.job.job import Job
from langslice.job.settings.spec import JobSpec
from langslice.toolbox import plugin_tools as runtime
from langslice.toolbox.catalog import enabled, verbs_for
from langslice.toolbox.view_options import view_edge_limit
from langslice.tools.bookkeeping import exports, history, notes, submit
from langslice.tools.changing import (
    damage,
    images,
    masks,
    positions,
    transforms,
)
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.events import EventLog, LiveCallback
from langslice.tools.landmarking import landmarks
from langslice.tools.looking import atlas, files, look, review, status, zoom
from langslice.tools.pipeline import ToolBox, declared_tool
from langslice.tools.run import Run

if TYPE_CHECKING:
    from langslice.toolbox.jobs import JobContext


TOOL_BODIES: dict[str, Callable[..., object]] = {
    "look": look.look_tool,
    "zoom": zoom.zoom_tool,
    "make_image": images.make_image_tool,
    "grep_atlas": atlas.grep_atlas_tool,
    "grep_atlas_view": atlas.grep_atlas_view_tool,
    "status": status.status_tool,
    "list_files": files.list_files_tool,
    "search_files": files.search_files_tool,
    "read_file": files.read_file_tool,
    "review_comments": review.review_comments_tool,
    "position_sections": positions.position_sections_tool,
    "interactive_transform": transforms.interactive_transform_tool,
    "mark_damage": damage.mark_damage_tool,
    "make_mask": masks.make_mask_tool,
    "note": notes.note_tool,
    "undo": history.undo_tool,
    "redo": history.redo_tool,
    "submit": submit.submit_tool,
    "elastix_affine": elastix_tool.elastix_affine_tool,
    "fireants_syn": fireants_tool.fireants_syn_tool,
    "set_landmarks": landmarks.set_landmarks_tool,
    "landmark_triangulation": landmark_tool.landmark_triangulation_tool,
    "export_maps": exports.export_maps_tool,
}


def build_tools(
    state: Stack,
    ctx: JobContext,
    spec: JobSpec,
    *,
    job: Job | None = None,
    on_event: LiveCallback | None = None,
    max_view_edge: int | None = None,
    level: str | None = None,
    scripting: bool = False,
    door: str = "agent",
    event_door: str | None = None,
    only: Collection[str] | None = None,
) -> ToolBox:
    """Build the tools this run's spec switches on, closed over *state*.

    Which tools, in which order, is the registry's
    (:func:`langslice.toolbox.catalog.enabled`); each tool's name, arguments and
    description are its declaration
    (:func:`langslice.tools.descriptions.render.declare`); each tool's body is
    in its module (:data:`TOOL_BODIES`).
    The tools sit on *job*; without one, a job is made around *state* in the
    context's job folder (an empty undo history, nothing written until the
    first write).
    *max_view_edge* is the largest picture the driver model takes (None: the
    run model's lane,
    :func:`langslice.toolbox.view_options.view_edge_limit`). *level* is
    the picture-size level the tools work at (None: the run's
    ``image_resolution``; the CLI passes "auto": its caller sizes every
    picture). *scripting* adds the verbs only scripts get (``Verb.scripting``:
    ``export_maps``), for the CLI and the library. *door* is who reads the
    declarations (``agent``, ``mcp``, ``cli``); MCP's host reads files with its
    own tools, so MCP has no host tools
    (:attr:`langslice.tools.pipeline.Verb.host_tool`). *event_door*
    is the door the job folder's ``logs/events.jsonl`` names for every call
    (None: *door*; the library's is ``library``). *only* names the tools to
    build of those the run has (None: all of them; MCP builds the ones it
    serves).

    Every call of every tool goes through the pipeline's steps
    (:data:`langslice.tools.pipeline.TOOL_STEPS`); its events go to
    *on_event* and to the job folder's ``logs/events.jsonl``.

    The in-tree engines' tools the run has, and the tools a job's
    ``plugins`` add, follow the others: declared from
    their own stubs, their bodies run by
    :mod:`langslice.toolbox.plugin_tools`, through the same steps; their
    provenance is recorded in ``job.json`` and kept on the box.
    """
    if job is None:
        job = Job(state, spec, layout=ctx.layout, results_path=ctx.results_path)
    if job.state is not state or job.spec is not spec:
        raise ValueError("build_tools: the job must hold this state and spec")
    if job.workspace is None:
        job.workspace = ctx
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
        max_view_edge=int(max_view_edge or view_edge_limit(ctx)),
        verbs=verbs_for(spec),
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
    if variant.plugins:
        bodies.update(runtime.bodies(run, variant))
        box.plugins = runtime.plugin_records(variant)
        runtime.record_plugins(job, box.plugins)
    box.tools = [
        declared_tool(name, bodies[name], box)
        for name in enabled(spec, scripting=scripting, host_reads_files=door == "mcp")
        if only is None or name in only
    ]
    return box
