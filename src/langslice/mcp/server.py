"""LangSlice tools for MCP hosts, with job folders and paged pictures.

The host owns its conversation; LangSlice owns validated settings, tool gates
and checkpoints. No model is called here.

One server holds every brain its agents opened (``start_job`` on each brain's
folder), so several registration agents of one session, or one agent with
several brains, share it. Every tool takes ``brain``, the brain it acts on,
needed once more than one brain is open.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from functools import partial
from io import FileIO, TextIOWrapper
from pathlib import Path
from typing import Any, BinaryIO

import anyio
from anyio import to_thread
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.server.lowlevel.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.session import ServerSession
from mcp.server.stdio import stdio_server
from mcp.types import ContentBlock, TextContent, ToolAnnotations

from langslice.core.pictures.opening import (
    CLAUDE_MAX_VIEW_EDGE,
)
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JOB_DIRNAME, locate_job_folder
from langslice.job.job import Job
from langslice.job.settings.spec import JobSpec
from langslice.mcp.pages import (
    describe_blocks,
    opening_pages,
    result_blocks,
    save_page,
)
from langslice.mcp.stdio import protocol_input
from langslice.toolbox.build import build_tools
from langslice.toolbox.call_log import TRACE_DIR_ENV, HostTrace
from langslice.toolbox.catalog import VERBS, enabled
from langslice.toolbox.jobs import (
    JobContext,
    NoJob,
    close_job,
    context,
    find,
    read_spec,
)
from langslice.toolbox.reference_card import write_card
from langslice.toolbox.served import SERVED
from langslice.tools.descriptions.door_text import (
    BRAIN_NOTES,
    BRAINS_SERVED,
    OPENING_BRAIN,
    OPENING_BRAIN_PAGE,
    PERSON_INSTRUCTIONS,
    opening_for_mcp,
    read_notes,
    review_lines,
)
from langslice.tools.descriptions.render import signed
from langslice.tools.descriptions.statement import (
    StatementFacts,
    brains_statement,
    job_statement,
)
from langslice.tools.pipeline import ToolBox

logger = logging.getLogger(__name__)

SERVER_NAME = "langslice"

START_JOB = (
    "Open a brain named in the message that launched you (its folder) and get its "
    "tools; call it once for each of your brains. Read every show_stack page of a "
    "brain before writing to it; no argument repeats the reply."
)

BRAIN = (
    "The brain this call acts on, by its name (as start_job's reply gives it); "
    "needed once more than one brain is open."
)

READ_ONLY_TOOLS = frozenset(name for name, verb in VERBS.items() if verb.kind == "read")

INSTRUCTIONS = (
    "LangSlice places histology sections in a brain atlas. Your brains come in the message "
    "that launched you; call `start_job` with each brain's folder first: it opens the brain "
    "and gives you its tools. Read every show_stack page of a brain before writing to it, "
    "and finish each brain with `submit`."
)


class LangSliceServer(FastMCP):
    """FastMCP, with the two members of its internals this door needs.

    FastMCP has no public way to read a registered tool or to reach the
    protocol server under it (to run it over the door's own streams); a
    subclass reaches both through its own protected members, here and nowhere
    else.
    """

    def registered_tool(self, name: str) -> Tool | None:
        """Return the tool registered under *name*, None when there is none."""
        return self._tool_manager.get_tool(name)

    def protocol_server(self) -> Server:
        """Return the protocol server this FastMCP serves."""
        return self._mcp_server

    def drop_schema_titles(self) -> None:
        """Take the ``title`` pydantic gives every argument and model out of
        each registered tool's input schema.

        A title restates the argument's name in other capitals ("Positions
        Mm"); the host sends every schema to the model on every turn, so the
        titles were about a tenth of what the tools cost it.
        """
        for tool in self._tool_manager.list_tools():
            tool.parameters = untitled(tool.parameters)


def untitled(schema: object) -> Any:
    """Return *schema* without its ``title`` keys, at every depth."""
    if isinstance(schema, dict):
        return {key: untitled(value) for key, value in schema.items() if key != "title"}
    if isinstance(schema, list):
        return [untitled(value) for value in schema]
    return schema


@dataclass
class Session:
    """One open job as this door holds it.

    ``job`` is the core :class:`~langslice.job.job.Job` (state, spec,
    undo/redo, checkpoint, submit gates), the one
    ``langslice.toolbox.jobs.open_folder`` opens; ``box`` is the tools this door
    serves over it (:data:`SERVED`), whose gates and delivery bookkeeping it
    shares with the ADK agent's; ``tools`` names every tool the job has, the
    ones a script calls as methods included.
    The rest is the door's own: the user's notes, the opening pages and the
    trace.
    """

    job: Job
    ctx: JobContext
    box: ToolBox
    trace: HostTrace | None
    tools: list[str] = field(default_factory=list)
    notes: str = ""
    pages: list[list[ContentBlock]] = field(default_factory=list)

    @property
    def spec(self) -> JobSpec:
        return self.job.spec

    @property
    def state(self) -> Stack:
        return self.job.state

    def close(self) -> None:
        """Let the job go: its pictures written (:func:`langslice.toolbox.jobs.close_job`,
        as every door ends a job). When another job replaces it and when the
        server stops."""
        try:
            close_job(self.job)
        except Exception:
            logger.warning("Could not finish the job in %s", self.job.folder, exc_info=True)


def brain_name(session: Session) -> str:
    """The name a session's brain goes by: its folder's name, or its images'
    folder's for a job folder beside its images (``<images>/langslice``)."""
    folder = Path(session.job.folder)
    return Path(session.ctx.image_folder).name if folder.name == JOB_DIRNAME else folder.name


def open_job(
    spec: JobSpec,
    atlas_loader: Callable[[str], Any] | None = None,
    folder: Path | None = None,
) -> Session:
    """Open *spec*'s folder the way the engine does, without a model: its
    job folder next to the images (``<images>/langslice``), or *folder*, a
    saved job's (the same place, as its index names it)."""
    job_folder = folder or locate_job_folder(spec.image_folder, spec.job_dir, emit=logger.info)
    ctx = context(spec, job_folder, atlas_loader=atlas_loader)
    job = Job.open(spec, ctx, folder=job_folder, results_path=ctx.results_path)
    spec = ctx.spec = job.spec
    write_card(job.layout)
    trace_dir = os.environ.get(TRACE_DIR_ENV)
    trace = HostTrace(trace_dir, ctx.image_folder) if trace_dir else None
    box = build_tools(
        job.state,
        ctx,
        spec,
        job=job,
        max_view_edge=CLAUDE_MAX_VIEW_EDGE,
        door="mcp",
        only=SERVED,
    )
    box.answers_crashes = True
    return Session(job, ctx, box, trace, tools=enabled(spec))


def mcp_statement(session: Session, *, scripting: str = "") -> str:
    """The job statement as the MCP door words it: the toolbox's tool names, its
    picture limit, the ``show_stack`` pages (drawn now when not yet), the
    user's notes. ``langslice job FOLDER launch``
    (:mod:`langslice.cli.job.launch`) embeds it in the message
    that launches the registration agent; *scripting* is the paragraph on
    scripts it adds after the opening's (``door_text.SCRIPTING``, filled)."""
    if not session.pages:
        session.pages = opening_pages(session)
    facts = StatementFacts.from_run(
        session.spec,
        session.state,
        session.ctx,
        tool_names=session.tools,
        max_resolution=session.box.max_view_edge,
    )
    opening = opening_for_mcp(len(session.pages), served_names(session))
    if scripting:
        opening = [*opening, "", scripting]
    review = review_lines(session.job.layout, session.state)
    return job_statement(
        facts,
        door="mcp",
        opening=opening,
        notes=session.notes,
        review=review,
    )


def brains_mcp_statement(
    named: list[tuple[str, Session]],
    *,
    scripting: str,
    notes: dict[str, str],
    instructions: str,
) -> str:
    """The statement for an agent given several brains, as the MCP door words it:
    what to do and how once, each brain's facts and constraints
    (:func:`~langslice.tools.descriptions.statement.brains_statement`), each
    brain's opening pages and notes, the MCP tools, the paragraph on scripts
    (*scripting*, filled) and the person's *instructions*."""
    facts = [
        (
            name,
            StatementFacts.from_run(
                session.spec,
                session.state,
                session.ctx,
                tool_names=session.tools,
                max_resolution=session.box.max_view_edge,
            ),
        )
        for name, session in named
    ]
    lines = [brains_statement(facts), ""]
    for name, session in named:
        if not session.pages:
            session.pages = opening_pages(session)
        pages = len(session.pages)
        template = OPENING_BRAIN_PAGE if pages == 1 else OPENING_BRAIN
        lines.append(template.format(name=name, pages=pages))
        said = " ".join(
            part for part in (read_notes(session.job.layout), notes.get(name, "")) if part.strip()
        )
        if said:
            lines.append(BRAIN_NOTES.format(name=name, notes=said))
    served = ["start_job", "show_stack", *served_names(named[0][1])]
    lines += [BRAINS_SERVED.format(served=f"{', '.join(served[:-1])} and {served[-1]}")]
    lines += ["", scripting]
    if instructions.strip():
        lines += ["", PERSON_INSTRUCTIONS, instructions.strip()]
    return "\n".join(lines)


def arm_opening(session: Session) -> int:
    """Require the opening pages to be read before any write (the toolbox's
    opening-read gate, :meth:`langslice.tools.pipeline.ToolBox.require_opening`);
    the number of pages."""
    if not session.pages:
        session.pages = opening_pages(session)
    session.box.require_opening(len(session.pages))
    return len(session.pages)


def served_names(session: Session) -> list[str]:
    """The tools of :data:`SERVED` the session's job has, in its toolbox's order
    (the toolbox holds those alone)."""
    return list(session.box.names)


def opened_reply(session: Session, name: str, others: int) -> list[ContentBlock]:
    """``start_job``'s reply for a brain a launching message named: the brain
    opened under *name*, its sections, and the pages of its opening; arms the
    opening-read gate. *others*: how many other brains the server holds."""
    pages = arm_opening(session)
    shown = "page 1" if pages == 1 else f"pages 1 to {pages}"
    naming = f'brain="{name}", ' if others else ""
    held = (
        f' {others + 1} brains are open: pass brain="{name}" to every tool for this one.'
        if others
        else ""
    )
    return [
        TextContent(
            type="text",
            text=(
                f"Brain {name} opened: {session.job.folder}. "
                f"{len(session.state.in_order())} sections. The opening is "
                f"show_stack({naming}page) {shown}: read every page before any write to it."
                f"{held}"
            ),
        )
    ]


def open_folder(
    path: str,
    spec_for: Callable[[str], JobSpec],
    atlas_loader: Callable[[str], Any] | None,
) -> Session:
    """The job of the folder the host names: an image folder or its job
    folder. A job made there (``langslice job FOLDER init``, any door)
    opens as it stands, with its saved settings and notes, resuming its
    checkpoint; a folder without one gets its job from this server's job
    flags (*spec_for*)."""
    try:
        folder = find(path)
    except NoJob:
        folder = None
    if folder is None:
        return open_job(spec_for(path), atlas_loader)
    session = open_job(read_spec(folder), atlas_loader, folder)
    session.notes = read_notes(session.job.layout)
    return session


def finish(session: Session) -> None:
    session.job.emit_results(session.ctx.progress)


class Brains:
    """The brains a server holds, by name (:func:`brain_name`), in the order opened."""

    def __init__(self, held: dict[str, Session]) -> None:
        self.held = held

    def named(self, folder: str) -> Session | None:
        """The open brain whose job folder or image folder is *folder*."""
        wanted = os.path.normcase(os.path.abspath(folder))
        for session in self.held.values():
            places = (session.ctx.image_folder, str(session.job.folder))
            if wanted in (os.path.normcase(os.path.abspath(place)) for place in places):
                return session
        return None

    def add(self, session: Session) -> str:
        """Hold *session*; the name it goes by (its brain's, numbered when taken)."""
        base = brain_name(session)
        name, number = base, 2
        while name in self.held:
            name, number = f"{base}-{number}", number + 1
        self.held[name] = session
        return name

    def pick(self, brain: str) -> Session:
        """The open brain *brain* names, or the only one open.

        Raises
        ------
        RefusedError
            ``BAD_ARGUMENT`` when none is open, when several are and *brain*
            names none, or when it names one that is not open.
        """
        if not self.held:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, "Open a brain first: start_job(image_folder=...)."
            )
        if brain:
            found = self.held.get(brain) or self.named(brain)
            if found is None:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"No open brain {brain!r}. Open: {', '.join(self.held)}.",
                )
            return found
        if len(self.held) > 1:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"Several brains are open ({', '.join(self.held)}): say which with brain=.",
            )
        return next(iter(self.held.values()))


def refusal_blocks(refusal: RefusedError) -> list[ContentBlock]:
    """A refusal as a tool's reply."""
    return [TextContent(type="text", text=json.dumps(refusal.payload()))]


def brain_tool(name: str, model: Callable[..., object], brains: Brains) -> Callable[..., Any]:
    """Wrap the toolbox tool *name* for MCP over every open brain: its
    docstring and arguments (those of *model*, the tool as one brain's toolbox
    holds it) plus ``brain``.

    ``tool_context`` is ADK's and is dropped from the schema; the tools accept
    ``None``. Each call runs in a worker thread of its own, so a long fit does
    not stall the protocol and the calls the agents make together run
    together, each brain's job held as each call needs it (the tool
    pipeline's ``_hold_job``).
    """
    signature = inspect.signature(model, eval_str=True)
    parameters = [p for key, p in signature.parameters.items() if key != "tool_context"]
    parameters.append(
        inspect.Parameter("brain", inspect.Parameter.KEYWORD_ONLY, default="", annotation=str)
    )

    async def run(brain: str = "", **kwargs: Any) -> list[ContentBlock]:
        try:
            session = brains.pick(brain)
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        tool = next((held for held in session.box.tools if held.__name__ == name), None)
        if tool is None:
            refused = RefusedError(RefusalCode.BAD_ARGUMENT, f"Brain {brain} has no tool {name}.")
            return refusal_blocks(refused)
        chosen = tool

        def invoke() -> object:
            result: object = chosen(**kwargs)
            if name == "submit" and session.state.submitted:
                finish(session)
            return result

        result = await to_thread.run_sync(invoke)
        blocks = result_blocks(result, job=session.job, tool=name)
        if session.trace is not None:
            session.trace.write(
                "tool_result", name=name, args=kwargs, content=describe_blocks(blocks)
            )
        return blocks

    run.__name__ = name
    run.__doc__ = (model.__doc__ or "") + "\n\nbrain: " + BRAIN
    return signed(
        run, signature.replace(parameters=parameters, return_annotation=list[ContentBlock])
    )


def strict_arguments(
    server: LangSliceServer,
    name: str,
    tool: Callable[..., Any],
    trace: Callable[[], HostTrace | None] = lambda: None,
    door_arguments: tuple[str, ...] = (),
) -> None:
    """Refuse unknown or misplaced arguments on the registered tool *name*.

    FastMCP validates arguments against a model built from the signature and
    drops keys it does not know, so a stray argument would run the tool with
    its default. The registered tool's argument check is replaced by one that
    first applies :func:`langslice.tools.arguments.argument_refusal` (the same
    rule the ADK plugin and the toolbox apply) to the arguments as sent, after
    FastMCP's JSON pre-parse of string-encoded objects, then
    :func:`~langslice.tools.arguments.normalize_arguments`, so what the ADK
    agent may send (a number where a filename belongs, a null picture option)
    passes FastMCP's schema check here too. A refusal is traced like any tool
    result (*trace*: the session's trace, when it keeps one). *door_arguments*
    are the door's own (``brain``): kept out of the tool's check and passed on.
    """
    from langslice.tools.arguments import argument_refusal, normalize_arguments

    registered = server.registered_tool(name)
    if registered is None:
        return
    metadata = registered.fn_metadata
    base = type(metadata)

    class Strict(base):
        async def call_fn_with_arg_validation(
            self,
            fn: Callable[..., Any],
            fn_is_async: bool,
            arguments_to_validate: dict[str, Any],
            arguments_to_pass_directly: dict[str, Any] | None,
        ) -> Any:
            parsed = self.pre_parse_json(arguments_to_validate)
            own = {key: parsed[key] for key in door_arguments if key in parsed}
            arguments = {key: value for key, value in parsed.items() if key not in own}
            refusal = argument_refusal(tool, arguments)
            if refusal is not None:
                blocks = result_blocks(refusal.payload())
                held = trace()
                if held is not None:
                    held.write(
                        "tool_result", name=name, args=arguments, content=describe_blocks(blocks)
                    )
                return blocks
            return await super().call_fn_with_arg_validation(
                fn,
                fn_is_async,
                {**normalize_arguments(tool, arguments), **own},
                arguments_to_pass_directly,
            )

    registered.fn_metadata = Strict.model_construct(
        **{field: getattr(metadata, field) for field in base.model_fields}
    )


async def tell_tools_changed(ctx: Context[ServerSession, object, object]) -> None:
    """Tell the host the tool list grew; a call made outside a host's request
    (a test, a script) has no host to tell."""
    try:
        session = ctx.session
    except ValueError:
        return
    await session.send_tool_list_changed()


def build_server(
    spec_for: Callable[[str], JobSpec],
    folder: str | None = None,
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    sessions: dict[str, Session] | None = None,
) -> LangSliceServer:
    """The server. *spec_for* turns a folder into this server's job spec,
    for a folder without a job (:func:`open_folder`).

    With *folder*, that brain opens now and its tools are listed from the
    start (for hosts that list tools only once, at startup: Claude Code in
    print mode ignores a later tool-list change); otherwise ``start_job``
    names a brain's folder and the tools appear then. Every brain opened
    stays open: each tool takes ``brain`` (:class:`Brains`). *atlas_loader*
    is for tests and offline hosts, as in the engine. *sessions* holds the
    open brains by name (the caller closes them when the server stops:
    :func:`serve`).
    """
    server = LangSliceServer(SERVER_NAME, instructions=INSTRUCTIONS)
    brains = Brains({} if sessions is None else sessions)
    listed: set[str] = set()

    def install(session: Session) -> tuple[str, bool]:
        """Hold *session* and list the tools of :data:`SERVED` its toolbox has
        (``session.box.tools``, declared by
        :mod:`langslice.tools.descriptions.render`) that no brain listed yet,
        and the door's own ``show_stack``; its name, and whether the list grew.
        Every other tool is a method of the brain in a script."""
        name = brains.add(session)
        grew = False
        for tool in session.box.tools:
            if tool.__name__ in listed:
                continue
            server.add_tool(
                brain_tool(tool.__name__, tool, brains),
                annotations=ToolAnnotations(readOnlyHint=tool.__name__ in READ_ONLY_TOOLS),
                structured_output=False,
            )
            strict_arguments(
                server,
                tool.__name__,
                tool,
                lambda: brains.pick("").trace if len(brains.held) == 1 else None,
                door_arguments=("brain",),
            )
            listed.add(tool.__name__)
            grew = True
        if "show_stack" not in listed:
            server.add_tool(
                show_stack,
                structured_output=False,
                annotations=ToolAnnotations(readOnlyHint=True),
            )
            listed.add("show_stack")
            grew = True
        server.drop_schema_titles()
        return name, grew

    async def show_stack(page: int, brain: str = "") -> list[ContentBlock]:
        """Read a brain's opening-picture page (1-based); read every page of a brain
        before writing to it. brain: the brain, needed once more than one is open."""
        try:
            session = brains.pick(brain)
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        if not session.pages:
            session.pages = await to_thread.run_sync(opening_pages, session)
        if not 1 <= page <= len(session.pages):
            raise ValueError(f"page must be between 1 and {len(session.pages)}")
        blocks = session.pages[page - 1]
        session.box.opening_read(page)
        save_page(session, page, blocks)
        if session.trace is not None:
            session.trace.write("show_stack", page=page, content=describe_blocks(blocks))
        return blocks

    async def start_job(
        image_folder: str = "",
        ctx: Context[ServerSession, object, object] | None = None,
    ) -> list[ContentBlock]:
        """:data:`START_JOB`: open a brain the launch message names and give its tools."""
        if not image_folder:
            refusal = RefusedError(
                RefusalCode.BAD_ARGUMENT, "Name a brain's folder: start_job(image_folder=...)."
            )
            return refusal_blocks(refusal)
        wanted = os.path.abspath(os.path.expanduser(image_folder))
        session = brains.named(wanted)
        if session is None:
            session = await to_thread.run_sync(partial(open_folder, wanted, spec_for, atlas_loader))
            _name, grew = install(session)
            if grew and ctx is not None:
                await tell_tools_changed(ctx)
        name = next(key for key, held in brains.held.items() if held is session)
        blocks = await to_thread.run_sync(opened_reply, session, name, len(brains.held) - 1)
        if session.trace is not None:
            session.trace.write("briefing", content=describe_blocks(blocks))
        return blocks

    server.add_tool(start_job, description=START_JOB, structured_output=False)
    server.drop_schema_titles()
    if folder is not None:
        install(open_folder(os.path.abspath(os.path.expanduser(folder)), spec_for, atlas_loader))
    return server


def serve(spec_for: Callable[[str], JobSpec], folder: str | None = None) -> None:
    """Run the server over stdio until the host disconnects.

    Scientific libraries print through Python and native stdout alike, so
    the protocol gets a private duplicate of stdout and everything else that
    writes there lands on stderr — the host's log. It reads a private
    duplicate of stdin too (:func:`langslice.mcp.stdio.protocol_input`):
    on Windows a module loaded while the protocol waits on the process's
    own stdin never finishes loading.
    """
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    sys.stdout.flush()
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with redirect_stdout(sys.stderr), protocol_input() as host_input:
        sessions: dict[str, Session] = {}
        server = build_server(spec_for, folder, sessions=sessions)
        try:
            anyio.run(_run_stdio, server, wire, host_input)
        finally:
            for session in sessions.values():
                session.close()


def initialization_options(server: LangSliceServer) -> InitializationOptions:
    """What the server tells the host when it connects: its capabilities with
    ``tools.listChanged``, so a host takes the tool list again when
    ``start_job`` installs a job's tools (``send_tool_list_changed``); a host
    ignores the notice from a server that does not advertise it."""
    lowlevel = server.protocol_server()
    return lowlevel.create_initialization_options(NotificationOptions(tools_changed=True))


async def _run_stdio(server: LangSliceServer, wire: FileIO, host_input: BinaryIO) -> None:
    text = TextIOWrapper(wire, encoding="utf-8", newline="\n", write_through=True)
    out = anyio.wrap_file(text)
    source = anyio.wrap_file(TextIOWrapper(host_input, encoding="utf-8", errors="replace"))
    streams = stdio_server(stdin=source, stdout=out)
    async with streams as (read_stream, write_stream):
        lowlevel = server.protocol_server()
        await lowlevel.run(read_stream, write_stream, initialization_options(server))
