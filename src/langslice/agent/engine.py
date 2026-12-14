"""The run: open the job, one agent session, results.

``run(spec)`` is the whole of ``langslice linear``. There is no node graph: one
job (:class:`langslice.job.job.Job`), one toolbox over it, one job
statement, and a session that ends at ``submit``. Every
write tool checkpoints, so a run that dies mid-way resumes from the checkpoint
with the state it had (and its undo history) — the agent is re-seeded, not
replayed.
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.genai import types

from langslice.agent.media import opening_parts, packaged_tools
from langslice.agent.scripts import python_tool
from langslice.agent.session import build_agent, run_agent_session
from langslice.agent.spend import UsageMeter
from langslice.core.atlas.load import load_atlas
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JobLayout, locate_job_folder
from langslice.job.job import Job
from langslice.job.settings.spec import JobSpec
from langslice.runtime.files import write_json_atomic
from langslice.runtime.gpu import gpu_slots
from langslice.runtime.machine import machine_words
from langslice.toolbox.build import build_tools
from langslice.toolbox.jobs import JobContext, close_job
from langslice.toolbox.reference_card import write_card
from langslice.tools.descriptions.description import AGENT_DOOR
from langslice.tools.descriptions.door_text import (
    AGENT_SCRIPTING,
    read_notes,
    status_and_notes,
)
from langslice.tools.descriptions.statement import (
    SYSTEM_PROMPT,
    StatementFacts,
    job_statement,
)
from langslice.tools.events import LiveCallback
from langslice.tools.pipeline import ToolBox

logger = logging.getLogger(__name__)

_RUN_LABEL = "linear_stack"

_NUDGE_NO_TOOL = (
    "You did not call a tool. Continue with the tools rather than in prose; "
    "call `submit` when the job is done."
)
_NUDGE_CONTINUE = "Continue; call `submit` when the job is done."

DEBRIEF_PROMPT = (
    "The job is submitted and nothing you say now changes it. This is a "
    "debrief for the people building this tool environment; answer in text "
    "and do not call any tool.\n"
    "1. Which tools or pieces of information did you reach for, or wish "
    "existed, that were not available — including while aligning sections: "
    "views, overlays, controls, measurements?\n"
    "2. Which tools behaved differently from what you expected, or were "
    "awkward to use as specified?\n"
    "3. What did you have to work around?\n"
    "4. Which tool environments you know does this resemble, and what did "
    "those have that this lacks?\n"
    "5. Your wishlist: what would you want in this environment to do this "
    "job well?"
)


@dataclass(kw_only=True)
class EngineContext(JobContext):
    """The agent driver's context: the core :class:`Workspace` and where the
    job's files go (:class:`~langslice.toolbox.jobs.JobContext`: the job folder,
    ``<images>/langslice``, and the results path the
    :class:`~langslice.job.job.Job` is opened at; the job owns them from
    then on), plus what only the driver needs: the model."""

    model: str


def build_context(
    spec: JobSpec,
    *,
    emit: Callable[[str], None] | None = None,
    atlas_loader: Callable[[str], Any] | None = None,
    job_folder: str | os.PathLike[str] | None = None,
) -> EngineContext:
    """Assemble an :class:`EngineContext` from a job spec.

    The job folder is *job_folder* when given (a saved job's), else
    :func:`~langslice.job.folder.layout.locate_job_folder` (``spec.job_dir``,
    next
    to the images, or ``~/.langslice/jobs/<id>/`` for a read-only folder).
    """
    from langslice.providers.oauth.transport import DEFAULT_REVIEW_MODEL

    folder = os.path.abspath(spec.image_folder)
    if job_folder is None:
        job_folder = locate_job_folder(folder, spec.job_dir, emit=emit or logger.info)
    job_folder = Path(job_folder)
    return EngineContext(
        settings=spec.image_settings(),
        spec=spec,
        image_folder=folder,
        job_folder=str(job_folder),
        results_path=spec.out or str(JobLayout(job_folder).results_file),
        model=spec.model or DEFAULT_REVIEW_MODEL,
        emit=emit,
        atlas_loader=atlas_loader or load_atlas,
    )


def build_seed_message(state: Stack, ctx: EngineContext, job: str) -> types.Content:
    """The first message: *job* (the job statement and the user's notes), the
    stack as ABBA-style strips (:mod:`langslice.core.pictures.opening`), the
    table."""
    parts: list[types.Part] = [types.Part.from_text(text=job), *opening_parts(state, ctx)]
    parts.append(types.Part.from_text(text=status_and_notes(state)))
    return types.Content(role="user", parts=parts)


def save_opening(box: ToolBox, seed: types.Content) -> list[str]:
    """Save the opening's pictures in the job folder, as the bytes sent;
    return the saved pictures' paths (written in the background)."""
    from langslice.job.pictures import PICTURE_FILE, captured

    pictures = [
        part.inline_data.data
        for part in seed.parts or []
        if part.inline_data is not None and part.inline_data.data
    ]
    try:
        with captured() as saved:
            box.job.views.save(tool="opening", pictures=[(data, None) for data in pictures])
        return [str(item.folder / PICTURE_FILE) for item in saved]
    except Exception:
        logger.warning("Could not queue the opening pictures", exc_info=True)
        return []


def with_seed_views(on_event: LiveCallback | None, views: list[str]) -> LiveCallback | None:
    """*on_event*, with the saved opening pictures' paths added to the seed
    event as ``views`` (hosts show them from the job folder, never bytes)."""
    if on_event is None or not views:
        return on_event
    forward = on_event

    def observe(event: dict[str, Any]) -> None:
        if event.get("kind") == "seed":
            event = {**event, "views": list(views)}
        forward(event)

    return observe


def background_message(job: Job) -> list[Any] | None:
    """What the session says when the model ends its turn while background
    work runs: it waits for the first piece to finish, then hands out every
    finished piece's notice and pictures (each once). None when no work ran
    or none finished since the last notices."""
    if job.background.running():
        job.background.wait_any()
    finished = job.background.notices()
    if not finished:
        return None
    items: list[Any] = ["Background work finished:\n" + "\n".join(work.notice for work in finished)]
    for work in finished:
        for number, image in zip(work.pictures, work.images, strict=False):
            items += [f"picture {number} ({work.id})", image]
    return items


def agent_tools(box: ToolBox) -> list[Any]:
    """The tools the model is given: the job's tools (``look``, ``status``,
    the landmark tools, ``submit``...) and the ``python`` tool, the only way
    it writes positions and transforms, packaged for the agent framework."""
    return packaged_tools([*box.tools, python_tool(box.job.layout)])


async def run_session(
    state: Stack,
    ctx: EngineContext,
    spec: JobSpec,
    box: ToolBox,
    *,
    on_event: LiveCallback | None = None,
) -> tuple[int, int]:
    """Drive the one stack session; return ``(tool_calls, turns)``."""
    facts = StatementFacts.from_run(
        spec, state, ctx, tool_names=box.names, max_resolution=box.max_view_edge
    )
    layout = box.job.layout
    scripting = AGENT_SCRIPTING.format(
        folder=layout.folder, machine=machine_words(), slots=gpu_slots()
    )
    statement = job_statement(facts, door=AGENT_DOOR, opening=[scripting], notes=read_notes(layout))
    agent = build_agent(
        model=ctx.model,
        name="linear_stack",
        instruction=SYSTEM_PROMPT,
        tools=agent_tools(box),
        reasoning=spec.reasoning,
    )
    sink: list[str] = []
    seed = build_seed_message(state, ctx, statement)
    on_event = with_seed_views(on_event, save_opening(box, seed))
    spend = UsageMeter(agent.model)

    def write_spend(monitor: UsageMeter) -> None:
        """``exports/spend.json``: the account so far, after every model
        call, and the final one when the session ends."""
        try:
            write_json_atomic(str(box.job.layout.spend_file), monitor.summary())
        except OSError:
            logger.warning("Could not write %s", box.job.layout.spend_file, exc_info=True)

    try:
        outcome = await run_agent_session(
            agent=agent,
            seed_message=seed,
            done=lambda: state.submitted,
            nudge_no_tool=_NUDGE_NO_TOOL,
            nudge_continue=_NUDGE_CONTINUE,
            run_label=_RUN_LABEL,
            debrief=DEBRIEF_PROMPT if spec.debrief else None,
            debrief_sink=sink,
            progress=ctx.progress,
            on_event=on_event,
            background=functools.partial(background_message, box.job),
            plugins=box.plugins,
            spend=spend,
            on_spend=write_spend,
            trace_mirror=box.job.layout.trace_dir,
        )
    finally:
        write_spend(spend)
    if sink and sink[0]:
        state.debrief = sink[0]
        box.job.checkpoints.write()
    return outcome


async def run(
    spec: JobSpec,
    *,
    emit: Callable[[str], None] | None = None,
    atlas_loader: Callable[[str], Any] | None = None,
    on_event: LiveCallback | None = None,
    prepare: Callable[[Path], object] | None = None,
) -> Stack:
    """Run one linear job and return the final stack state. *prepare* gets
    the job folder once the job is open, before the session (the CLI writes
    the scripts' ``LIBRARY.md`` there)."""
    ctx = build_context(spec, emit=emit, atlas_loader=atlas_loader)
    job = Job.open(spec, ctx, folder=ctx.job_folder, results_path=ctx.results_path)
    spec = ctx.spec = job.spec
    write_card(job.layout)
    if prepare is not None:
        prepare(job.layout.folder)
    state = job.state

    box = build_tools(state, ctx, spec, job=job, on_event=on_event)
    try:
        tool_calls, turns = await run_session(state, ctx, spec, box, on_event=on_event)
    finally:
        close_job(job)
    ctx.progress(
        f"[session] {tool_calls} tool call(s) over {turns} turn(s); "
        + ("submitted" if state.submitted else "no submission")
    )
    if not state.submitted:
        state.notes.append(f"session: no submission within {turns} turns")

    return job.emit_results(ctx.progress)
