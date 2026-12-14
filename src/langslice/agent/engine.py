"""The run: open the job, one agent session, results.

``run(spec)`` is the whole of ``langslice linear``. There is no node graph: one
job (:class:`langslice.job.job.Job`), one toolbox over it, one job
statement, and a session that ends at ``submit``. Every
write tool checkpoints, so a run that dies mid-way resumes from the checkpoint
with the state it had — the agent is re-seeded, not
replayed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from google.genai import types

from langslice.agent.media import opening_parts, packaged_tools
from langslice.agent.scripts import python_tool
from langslice.agent.session import build_agent, run_agent_session
from langslice.agent.spend import UsageMeter
from langslice.core.stack.stack import Stack
from langslice.job.settings.spec import JobSpec
from langslice.providers.table import DEFAULT_REVIEW_MODEL
from langslice.runtime.files import write_json_atomic
from langslice.runtime.machine import machine_words
from langslice.runtime.slots import gpu_slots
from langslice.toolbox.build import build_tools
from langslice.toolbox.jobs import create
from langslice.toolbox.view_options import view_edge_limit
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

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace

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


def build_seed_message(state: Stack, ctx: Workspace, model: str, job: str) -> types.Content:
    """The first message: *job* (the job statement and the user's notes), the
    stack as ABBA-style strips (:mod:`langslice.core.pictures.opening`) sized for
    *model*, the table."""
    parts: list[types.Part] = [
        types.Part.from_text(text=job),
        *opening_parts(state, ctx, model),
    ]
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


def agent_tools(box: ToolBox) -> list[Any]:
    """The tools the model is given: the job's tools (``look``, ``status``,
    the landmark tools, ``submit``...) and the ``python`` tool, the only way
    it writes positions and transforms, packaged for the agent framework."""
    return packaged_tools([*box.tools, python_tool(box.job.layout)])


async def run_session(
    box: ToolBox,
    model: str,
    *,
    on_event: LiveCallback | None = None,
) -> tuple[int, int]:
    """Drive the one stack session of *box*'s job with *model*; return
    ``(tool_calls, turns)``."""
    job = box.job
    state, spec, ctx = job.state, job.spec, job.workspace
    assert ctx is not None
    facts = StatementFacts.from_run(
        spec, state, ctx, tool_names=box.names, max_resolution=box.max_view_edge
    )
    layout = box.job.layout
    scripting = AGENT_SCRIPTING.format(
        folder=layout.folder, machine=machine_words(), slots=gpu_slots()
    )
    statement = job_statement(facts, door=AGENT_DOOR, opening=[scripting], notes=read_notes(layout))
    agent = build_agent(
        model=model,
        name="linear_stack",
        instruction=SYSTEM_PROMPT,
        tools=agent_tools(box),
        reasoning=spec.reasoning,
    )
    sink: list[str] = []
    seed = build_seed_message(state, ctx, model, statement)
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
    model = spec.model or DEFAULT_REVIEW_MODEL
    opened = create(spec, atlas_loader=atlas_loader, emit=emit)
    job = opened.job
    if prepare is not None:
        prepare(job.layout.folder)
    state = job.state
    box = build_tools(job, max_view_edge=view_edge_limit(model), on_event=on_event)
    try:
        tool_calls, turns = await run_session(box, model, on_event=on_event)
    finally:
        opened.close()
    progress = opened.ctx.progress
    progress(
        f"[session] {tool_calls} tool call(s) over {turns} turn(s); "
        + ("submitted" if state.submitted else "no submission")
    )
    if not state.submitted:
        state.notes.append(f"session: no submission within {turns} turns")

    return job.emit_results(progress)
