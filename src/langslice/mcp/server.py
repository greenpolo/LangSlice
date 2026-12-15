"""LangSlice tools for MCP hosts, with job folders and paged pictures.

The host owns its conversation; LangSlice owns validated settings, tool gates
and checkpoints. No model is called here.

One server holds every brain its agents opened (``start_job`` on each brain's
folder), so several registration agents of one session, or one agent with
several brains, share it. Every tool takes ``brain``, the brain it acts on,
needed once more than one brain is open.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from collections.abc import Callable, Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass, field, replace
from functools import partial
from io import FileIO, TextIOWrapper
from pathlib import Path
from typing import Any, BinaryIO

import anyio
from anyio import to_thread
from mcp.server.lowlevel.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import ContentBlock, TextContent, Tool, ToolAnnotations
from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from langslice.core.pictures.opening import CLAUDE_MAX_VIEW_EDGE
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.job.folder.layout import JOB_DIRNAME
from langslice.job.job import Job
from langslice.job.settings.spec import JobSpec
from langslice.mcp.pages import opening_pages, result_blocks, save_page
from langslice.mcp.stdio import protocol_input
from langslice.toolbox.build import build_tools
from langslice.toolbox.catalog import VERBS, enabled
from langslice.toolbox.jobs import NoJob, Opened, create, find, read_spec
from langslice.toolbox.served import SERVED
from langslice.tools.arguments import normalize_arguments
from langslice.tools.descriptions.description import DescriptionFacts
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
from langslice.tools.descriptions.render import declaration
from langslice.tools.descriptions.statement import (
    StatementFacts,
    brains_statement,
    job_statement,
)
from langslice.tools.events import EventLog, plain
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


SHOW_STACK = (
    "Read a brain's opening-picture page (1-based); read every page of a brain\n"
    "        before writing to it. brain: the brain, needed once more than one is open."
)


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

    ``opened`` is the job as every door opens it
    (:mod:`langslice.toolbox.jobs`); ``box`` is the tools this door
    serves over it (:data:`SERVED`), whose gates and delivery bookkeeping it
    shares with the ADK agent's; ``tools`` names every tool the job has, the
    ones a script calls as methods included.
    The rest is the door's own: the user's notes and the opening pages.
    """

    opened: Opened
    box: ToolBox
    tools: list[str] = field(default_factory=list)
    notes: str = ""
    pages: list[list[ContentBlock]] = field(default_factory=list)

    @property
    def job(self) -> Job:
        return self.opened.job

    @property
    def ctx(self) -> Workspace:
        return self.opened.ctx

    @property
    def spec(self) -> JobSpec:
        return self.job.spec

    @property
    def state(self) -> Stack:
        return self.job.state

    def close(self) -> None:
        """Let the job go: its pictures written (:meth:`Opened.close`, as every
        door ends a job). When the server stops."""
        try:
            self.opened.close()
        except Exception:
            logger.warning("Could not finish the job in %s", self.job.folder, exc_info=True)


def brain_name(session: Session) -> str:
    """The name a session's brain goes by: its folder's name, or its images'
    folder's for a job folder beside its images (``<images>/langslice``)."""
    folder = Path(session.job.folder)
    return Path(session.ctx.image_folder).name if folder.name == JOB_DIRNAME else folder.name


def open_job(opened: Opened) -> Session:
    """The session of a job opened for this door (:mod:`langslice.toolbox.jobs`):
    the tools of :data:`SERVED` over it, its pictures at Claude's size."""
    box = build_tools(
        opened.job,
        max_view_edge=CLAUDE_MAX_VIEW_EDGE,
        door="mcp",
        only=SERVED,
    )
    box.answers_crashes = True
    return Session(opened, box, tools=enabled())


def statement_facts(session: Session) -> StatementFacts:
    """The facts of a brain's job statement as this door states them: every
    tool the job has, the pictures at the door's size."""
    return StatementFacts.from_run(
        session.spec,
        session.state,
        session.ctx,
        tool_names=session.tools,
        max_resolution=session.box.max_view_edge,
    )


def mcp_statement(session: Session, *, scripting: str = "") -> str:
    """The job statement as the MCP door words it: the toolbox's tool names, its
    picture limit, the ``show_stack`` pages (drawn now when not yet), the
    user's notes. ``langslice job FOLDER launch``
    (:mod:`langslice.cli.job.launch`) embeds it in the message
    that launches the registration agent; *scripting* is the paragraph on
    scripts it adds after the opening's (``door_text.SCRIPTING``, filled)."""
    if not session.pages:
        session.pages = opening_pages(session)
    facts = statement_facts(session)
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
    lines = [brains_statement([(name, statement_facts(held)) for name, held in named]), ""]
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
        return open_job(create(spec_for(path), atlas_loader=atlas_loader, door="mcp"))
    opened = create(read_spec(folder), folder=folder, atlas_loader=atlas_loader, door="mcp")
    session = open_job(opened)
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


class ToolFailed(Exception):
    """A call the door could not run; the host reads the message as the
    error result."""


@dataclass(frozen=True)
class Listed:
    """One tool as this door lists it, and the model its arguments are
    checked against (the schema the host was given)."""

    tool: Tool
    arguments: type[BaseModel]
    parameters: Mapping[str, object] = field(default_factory=dict[str, object])


def listed(
    name: str,
    description: str,
    parameters: Mapping[str, tuple[object, object]],
    *,
    read_only: bool | None,
) -> Listed:
    """Declare tool *name* with *parameters* (``{argument: (type, default)}``,
    ``...`` for a required one): its input schema is pydantic's for them, the
    titles taken out (:func:`untitled`); an argument outside them is the
    toolbox's to refuse."""
    fields: dict[str, Any] = dict(parameters)
    model = create_model(
        f"{name}Arguments",
        __config__=ConfigDict(extra="forbid", arbitrary_types_allowed=True),
        **fields,
    )
    schema = untitled(model.model_json_schema())
    schema.pop("additionalProperties", None)
    tool = Tool(
        name=name,
        description=description,
        inputSchema=schema,
        annotations=None if read_only is None else ToolAnnotations(readOnlyHint=read_only),
    )
    return Listed(tool, model, {key: annotation for key, (annotation, _) in parameters.items()})


def union_facts(variants: list[DescriptionFacts]) -> DescriptionFacts:
    """The facts a listing declares for brains of these *variants*: an
    argument any brain offers is offered (``resolution`` when any brain lets the
    caller size its pictures, ``view`` unless every brain forces one)."""
    first = variants[0]
    return replace(
        first,
        auto=any(held.auto for held in variants),
        forced_view=all(held.forced_view for held in variants),
    )


def log_door_call(
    session: Session, name: str, arguments: Mapping[str, Any], *, failed: bool, status: str
) -> None:
    """Write the ``tool_start`` and ``tool_end`` lines of a call the door itself
    answers (``start_job``, ``show_stack``) or refuses before a brain's tool
    runs, in the brain's ``logs/events.jsonl`` as a toolbox call's are."""
    log = EventLog(session.job, "mcp")
    fields: dict[str, Any] = {
        "name": name,
        "execution_id": uuid.uuid4().hex,
        "args": plain(dict(arguments)),
    }
    log({"kind": "tool_start", **fields})
    log({"kind": "tool_end", **fields, "failed": failed, "response": {"status": status}})


def served_listing(name: str, facts: DescriptionFacts) -> Listed:
    """The toolbox tool *name* as this door lists it: its declaration for a
    run of *facts* (:func:`~langslice.tools.descriptions.render.declaration`)
    and ``brain``."""
    declared = declaration(name, facts)
    parameters: dict[str, tuple[object, object]] = {
        key: (
            parameter.annotation,
            ... if parameter.default is parameter.empty else parameter.default,
        )
        for key, parameter in declared.signature.parameters.items()
    }
    parameters["brain"] = (str, "")
    return listed(
        name,
        declared.doc + "\n\nbrain: " + BRAIN,
        parameters,
        read_only=name in READ_ONLY_TOOLS,
    )


def checked(
    entry: Listed, name: str, arguments: Mapping[str, Any], tool: Callable[..., object] | None
) -> tuple[dict[str, Any], bool]:
    """*arguments* as the listed schema takes them, and whether they fit it.

    A JSON text where an object, list or number belongs is read as JSON; with
    the toolbox *tool*, a number where a section's filename belongs becomes
    its text (:func:`~langslice.tools.arguments.normalize_arguments`). Then the
    tool's argument model checks and converts them, every argument given
    (defaults filled). When some argument is not the tool's, they are given
    back as they are, unchecked, for the toolbox to refuse with every one it
    does not know. ``ToolFailed`` when an argument does not fit the schema.
    """
    given = dict(arguments)
    for key, value in arguments.items():
        if isinstance(value, str) and entry.parameters.get(key, str) is not str:
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, str | int | float):
                given[key] = parsed
    if tool is not None:
        given = normalize_arguments(tool, given)
    try:
        model = entry.arguments.model_validate(given)
    except ValidationError as exc:
        if any(error["type"] == "extra_forbidden" for error in exc.errors()):
            return given, False
        raise ToolFailed(f"Error executing tool {name}: {exc}") from exc
    return {key: getattr(model, key) for key in type(model).model_fields}, True


class Door:
    """The MCP door: a low-level MCP :class:`~mcp.server.lowlevel.server.Server`
    whose tools are the toolbox's over every brain it holds (:class:`Brains`),
    plus its own ``start_job`` and ``show_stack``.

    The tools are listed from the toolbox's declarations with ``brain`` added
    (:func:`served_listing`); a call is checked against the schema it was
    listed with and handed to the brain's toolbox, whose pipeline refuses an
    argument the tool does not take. Each call runs in a worker thread of its
    own, so a long fit does not stall the protocol and the calls the agents
    make together run together, each brain's job held as each call needs it
    (the tool pipeline's ``_hold_job``).
    """

    def __init__(
        self,
        spec_for: Callable[[str], JobSpec],
        *,
        atlas_loader: Callable[[str], Any] | None = None,
        sessions: dict[str, Session] | None = None,
    ) -> None:
        self.spec_for = spec_for
        self.atlas_loader = atlas_loader
        self.brains = Brains({} if sessions is None else sessions)
        self.listing: dict[str, Listed] = {
            "start_job": listed("start_job", START_JOB, {"image_folder": (str, "")}, read_only=None)
        }
        self.variants: list[DescriptionFacts] = []
        self.own: dict[tuple[str, DescriptionFacts], Listed] = {}
        self.server: Server[Any, Any] = Server(SERVER_NAME, instructions=INSTRUCTIONS)
        self.server.list_tools()(self.list_tools)
        self.server.call_tool(validate_input=False)(self.call_tool)

    async def list_tools(self) -> list[Tool]:
        """The tools listed so far, in the order they were added."""
        return [entry.tool for entry in self.listing.values()]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> list[ContentBlock]:
        """Run the listed tool *name*; ``ToolFailed`` for a tool not listed or
        a call that does not fit its schema."""
        entry = self.listing.get(name)
        if entry is None:
            raise ToolFailed(f"Unknown tool: {name}")
        if name in ("start_job", "show_stack"):
            known = {key: value for key, value in arguments.items() if key in entry.parameters}
            given, _fits = checked(entry, name, known, None)
            if name == "start_job":
                return await self.start_job(**given)
            return await self.show_stack(**given)
        brain = str(arguments.get("brain") or "")
        try:
            session = self.brains.pick(brain)
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        tool = next((held for held in session.box.tools if held.__name__ == name), None)
        if tool is None:
            refused = RefusedError(RefusalCode.BAD_ARGUMENT, f"Brain {brain} has no tool {name}.")
            log_door_call(session, name, arguments, failed=True, status="refused")
            return refusal_blocks(refused)
        try:
            given, _fits = checked(self.declared_for(name, session), name, arguments, tool)
        except ToolFailed:
            log_door_call(session, name, arguments, failed=True, status="error")
            raise
        sent = {key: value for key, value in given.items() if key != "brain"}

        def invoke() -> object:
            result: object = tool(**sent)
            if name == "submit" and session.state.submitted:
                finish(session)
            return result

        result = await to_thread.run_sync(invoke)
        return result_blocks(result, job=session.job, tool=name)

    def declared_for(self, name: str, session: Session) -> Listed:
        """The tool *name* as the brain of *session* declares it: what a call to
        that brain is checked against, while the host is listed the union of
        the brains' arguments (:func:`union_facts`)."""
        key = (name, session.box.variant)
        if key not in self.own:
            self.own[key] = served_listing(name, session.box.variant)
        return self.own[key]

    def install(self, session: Session) -> tuple[str, bool]:
        """Hold *session* and list the tools of :data:`SERVED` its toolbox has
        that no brain listed yet, and the door's own ``show_stack``; its name,
        and whether the list grew or changed. A brain that offers an argument
        the listed tools lack widens them to the union of the brains'
        arguments (:func:`union_facts`). Every other tool is a method of the
        brain in a script."""
        name = self.brains.add(session)
        before = union_facts(self.variants) if self.variants else None
        self.variants.append(session.box.variant)
        facts = union_facts(self.variants)
        grew = False
        for tool in session.box.tools:
            if tool.__name__ not in self.listing or facts != before:
                self.listing[tool.__name__] = served_listing(tool.__name__, facts)
                grew = True
        if "show_stack" not in self.listing:
            self.listing["show_stack"] = listed(
                "show_stack",
                SHOW_STACK,
                {"page": (int, ...), "brain": (str, "")},
                read_only=True,
            )
            grew = True
        return name, grew

    async def show_stack(self, page: int, brain: str = "") -> list[ContentBlock]:
        """:data:`SHOW_STACK`."""
        try:
            session = self.brains.pick(brain)
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        if not session.pages:
            session.pages = await to_thread.run_sync(opening_pages, session)
        if not 1 <= page <= len(session.pages):
            log_door_call(
                session, "show_stack", {"page": page, "brain": brain}, failed=True, status="error"
            )
            raise ToolFailed(
                f"Error executing tool show_stack: page must be between 1 and {len(session.pages)}"
            )
        blocks = session.pages[page - 1]
        log_door_call(
            session, "show_stack", {"page": page, "brain": brain}, failed=False, status="ok"
        )
        session.box.opening_read(page)
        save_page(session, page, blocks)
        return blocks

    async def start_job(self, image_folder: str = "") -> list[ContentBlock]:
        """:data:`START_JOB`: open a brain the launch message names and give its tools."""
        if not image_folder:
            refusal = RefusedError(
                RefusalCode.BAD_ARGUMENT, "Name a brain's folder: start_job(image_folder=...)."
            )
            return refusal_blocks(refusal)
        wanted = os.path.abspath(os.path.expanduser(image_folder))
        session = self.brains.named(wanted)
        if session is None:
            session = await to_thread.run_sync(
                partial(open_folder, wanted, self.spec_for, self.atlas_loader)
            )
            _name, grew = self.install(session)
            if grew:
                await self.tell_tools_changed()
        name = next(key for key, held in self.brains.held.items() if held is session)
        log_door_call(
            session, "start_job", {"image_folder": image_folder}, failed=False, status="ok"
        )
        return await to_thread.run_sync(opened_reply, session, name, len(self.brains.held) - 1)

    async def tell_tools_changed(self) -> None:
        """Tell the host the tool list grew; a call made outside a host's
        request (a test, a script) has no host to tell."""
        try:
            context = self.server.request_context
        except LookupError:
            return
        await context.session.send_tool_list_changed()


def build_server(
    spec_for: Callable[[str], JobSpec],
    folder: str | None = None,
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    sessions: dict[str, Session] | None = None,
) -> Door:
    """The door. *spec_for* turns a folder into this server's job spec,
    for a folder without a job (:func:`open_folder`).

    With *folder*, that brain opens now and its tools are listed from the
    start (for hosts that list tools only once, at startup: Claude Code in
    print mode ignores a later tool-list change); otherwise ``start_job``
    names a brain's folder and the tools appear then. Every brain opened
    stays open: each tool takes ``brain`` (:class:`Brains`). *atlas_loader*
    is for tests and offline hosts. *sessions* holds the open brains by name
    (the caller closes them when the server stops: :func:`serve`).
    """
    door = Door(spec_for, atlas_loader=atlas_loader, sessions=sessions)
    if folder is not None:
        door.install(
            open_folder(os.path.abspath(os.path.expanduser(folder)), spec_for, atlas_loader)
        )
    return door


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
        door = build_server(spec_for, folder, sessions=sessions)
        try:
            anyio.run(_run_stdio, door.server, wire, host_input)
        finally:
            for session in sessions.values():
                session.close()


def initialization_options(server: Server[Any, Any]) -> InitializationOptions:
    """What the server tells the host when it connects: its capabilities with
    ``tools.listChanged``, so a host takes the tool list again when
    ``start_job`` installs a job's tools (``send_tool_list_changed``); a host
    ignores the notice from a server that does not advertise it."""
    return server.create_initialization_options(NotificationOptions(tools_changed=True))


async def _run_stdio(server: Server[Any, Any], wire: FileIO, host_input: BinaryIO) -> None:
    text = TextIOWrapper(wire, encoding="utf-8", newline="\n", write_through=True)
    out = anyio.wrap_file(text)
    source = anyio.wrap_file(TextIOWrapper(host_input, encoding="utf-8", errors="replace"))
    streams = stdio_server(stdin=source, stdout=out)
    async with streams as (read_stream, write_stream):
        await server.run(read_stream, write_stream, initialization_options(server))
