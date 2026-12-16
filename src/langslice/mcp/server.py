"""LangSlice tools for MCP hosts, with job folders and paged pictures.

The host owns its conversation; LangSlice owns validated settings, tool gates and checkpoints."""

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
from mcp.types import ContentBlock, ImageContent, TextContent, Tool, ToolAnnotations
from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from langslice.core.pictures.jpeg import JPEG_QUALITY
from langslice.core.pictures.opening import CLAUDE_MAX_VIEW_EDGE
from langslice.core.pictures.sizes import asked_edge, picture_edge
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.job.folder.layout import JOB_DIRNAME
from langslice.job.job import Job
from langslice.job.project import safe_name
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tool_table import TOOLS, enabled
from langslice.mcp.budget import ANTIGRAVITY_JPEG_QUALITY, PictureBudget, is_antigravity
from langslice.mcp.pages import opening_pages, result_blocks, save_page
from langslice.mcp.stdio import protocol_input
from langslice.verbs.arguments import normalize_arguments
from langslice.verbs.build import build_tools
from langslice.verbs.descriptions.description import PICTURE_SIZE_NAME, DescriptionFacts
from langslice.verbs.descriptions.door_text import read_notes
from langslice.verbs.descriptions.render import declaration
from langslice.verbs.events import EventLog, plain
from langslice.verbs.jobs import NoJob, Opened, create, find, read_spec
from langslice.verbs.pipeline import ToolBox
from langslice.verbs.served import SERVED

logger = logging.getLogger(__name__)

SERVER_NAME = "langslice"

START_JOB = (
    "Open a brain named in the message that launched you (its folder) and get its "
    "tools; call it once for each of your brains. Read every show_stack page of a "
    "brain before writing to it."
)

BRAIN = (
    "The brain this call acts on, by its name (as start_job's reply gives it); "
    "needed once more than one brain is open."
)

READ_ONLY_TOOLS = frozenset(name for name, verb in TOOLS.items() if verb.kind == "read")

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
    """One open job as this door holds it: ``opened`` the job as every door opens it, ``box`` the
    tools this door serves over it (:data:`SERVED`), ``tools`` every tool the job has (script
    methods included), and the door's own user notes and opening pages."""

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
        """Let the job go: its pictures written, as every door ends a job."""
        try:
            self.opened.close()
        except Exception:
            logger.warning("Could not finish the job in %s", self.job.folder, exc_info=True)


def brain_name(session: Session) -> str:
    """The name a session's brain goes by: its folder's name, or its images' folder's, made safe
    as a project names a brain (:func:`~langslice.job.project.safe_name`)."""
    folder = Path(session.job.folder)
    named = Path(session.ctx.image_folder) if folder.name == JOB_DIRNAME else folder
    return safe_name(named.name)


def open_job(opened: Opened) -> Session:
    """The session of a job opened for this door: the tools of :data:`SERVED` over it."""
    box = build_tools(
        opened.job,
        max_view_edge=CLAUDE_MAX_VIEW_EDGE,
        door="mcp",
        only=SERVED,
    )
    box.answers_crashes = True
    return Session(opened, box, tools=enabled())


def arm_opening(session: Session, quality: int = JPEG_QUALITY) -> int:
    """Require the opening pages to be read before any write; the number of pages. A brain
    already written to was opened before (a host restarted the server): no page is required."""
    if not session.pages:
        session.pages = opening_pages(session, quality)
    if session.job.journal.last_step <= 0:
        session.box.require_opening(len(session.pages))
    return len(session.pages)


def opened_reply(
    session: Session, name: str, others: int, quality: int = JPEG_QUALITY
) -> list[ContentBlock]:
    """``start_job``'s reply for a brain a launching message named; arms the opening-read gate."""
    pages = arm_opening(session, quality)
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
    """The job of the folder the host names: an image folder or its job folder.

    A job made there opens as it stands; a folder without one gets its job from the job flags
    (*spec_for*)."""
    try:
        folder = find(path)
    except NoJob:
        return open_job(create(spec_for(path), atlas_loader=atlas_loader, door="mcp"))
    opened = create(read_spec(folder), folder=folder, atlas_loader=atlas_loader, door="mcp")
    session = open_job(opened)
    session.notes = read_notes(session.job.layout)
    return session


def finish(session: Session) -> None:
    session.job.close()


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
        """The open brain *brain* names, or the only one open; ``BAD_ARGUMENT`` when it is ambiguous
        or not open."""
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
    """A call the door could not run; the host reads the message as the error result."""


@dataclass(frozen=True)
class Listed:
    """One tool as this door lists it, and the model its arguments are checked against."""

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
    """Declare tool *name* with *parameters* (``{argument: (type, default)}``, ``...`` required)."""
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
    """The facts a listing declares for brains of these *variants*: an argument any brain offers."""
    first = variants[0]
    return replace(
        first,
        auto=any(held.auto for held in variants),
        forced_view=all(held.forced_view for held in variants),
    )


def log_door_call(
    session: Session, name: str, arguments: Mapping[str, Any], *, failed: bool, status: str
) -> None:
    """Write the ``tool_start``/``tool_end`` lines of a call the door itself answers or refuses."""
    log = EventLog(session.job, "mcp")
    fields: dict[str, Any] = {
        "name": name,
        "execution_id": uuid.uuid4().hex,
        "args": plain(dict(arguments)),
    }
    log({"kind": "tool_start", **fields})
    log({"kind": "tool_end", **fields, "failed": failed, "response": {"status": status}})


def served_listing(name: str, facts: DescriptionFacts) -> Listed:
    """The toolbox tool *name* as this door lists it, declared for a run of *facts*."""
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

    A JSON text where an object, list or number belongs is read as JSON; with the toolbox *tool*,
    a number where a section's filename belongs becomes its text. When some argument is not the
    tool's they are given back unchecked, for the toolbox to refuse. ``ToolFailed`` when an
    argument does not fit.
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
    """The MCP door: a low-level MCP server whose tools are the toolbox's over every brain it holds.

    It adds its own ``start_job`` and ``show_stack``; every tool is listed from the start, so a
    host that never refreshes its list still sees them, and one called before ``start_job`` is
    refused naming it. A call is checked against the schema it was
    listed with and handed to the brain's toolbox. Each call runs in a worker thread of its own.
    """

    def __init__(
        self,
        spec_for: Callable[[str], JobSpec],
        *,
        atlas_loader: Callable[[str], Any] | None = None,
        sessions: dict[str, Session] | None = None,
        harness: str = "",
    ) -> None:
        self.spec_for = spec_for
        self.harness = harness
        self.atlas_loader = atlas_loader
        self.brains = Brains({} if sessions is None else sessions)
        self.listing: dict[str, Listed] = {
            "start_job": listed(
                "start_job", START_JOB, {"image_folder": (str, "")}, read_only=None
            ),
            "show_stack": listed(
                "show_stack",
                SHOW_STACK,
                {"page": (int, ...), "brain": (str, "")},
                read_only=True,
            ),
            **{name: served_listing(name, DescriptionFacts(door="mcp")) for name in SERVED},
        }
        self.variants: list[DescriptionFacts] = []
        self.own: dict[tuple[str, DescriptionFacts], Listed] = {}
        self.client = ""
        self.budget = PictureBudget()
        self.server: Server[Any, Any] = Server(SERVER_NAME, instructions=INSTRUCTIONS)
        self.server.list_tools()(self.list_tools)
        self.server.call_tool(validate_input=False)(self.call_tool)

    async def list_tools(self) -> list[Tool]:
        """The tools listed so far, in the order they were added."""
        return [entry.tool for entry in self.listing.values()]

    @property
    def antigravity(self) -> bool:
        """Whether the host is Antigravity: ``langslice mcp --harness antigravity`` (as the
        Antigravity plugin starts it), or the ``clientInfo.name`` it sent at ``initialize``."""
        if is_antigravity(self.harness):
            return True
        try:
            params = self.server.request_context.session.client_params
        except LookupError:
            params = None
        if params is not None:
            self.client = params.clientInfo.name
        return is_antigravity(self.client)

    def counted(self, blocks: list[ContentBlock]) -> list[ContentBlock]:
        """*blocks* with the picture bytes added to the session's total, and on Antigravity a last
        line saying how much of its budget that is."""
        sent = sum(len(block.data) * 3 // 4 for block in blocks if isinstance(block, ImageContent))
        self.budget.add(sent)
        if sent and self.antigravity:
            blocks = [*blocks, TextContent(type="text", text=self.budget.line())]
        return blocks

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> list[ContentBlock]:
        """Run the listed tool *name*; ``ToolFailed`` for a tool not listed or a misfit call."""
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

        small = self.antigravity
        halve = small and not sent.get(PICTURE_SIZE_NAME)

        def invoke() -> object:
            if halve:
                with asked_edge(picture_edge(session.ctx) // 2):
                    result: object = tool(**sent)
            else:
                result = tool(**sent)
            if name == "submit" and session.state.submitted:
                finish(session)
            return result

        result = await to_thread.run_sync(invoke)
        quality = ANTIGRAVITY_JPEG_QUALITY if small else JPEG_QUALITY
        blocks = self.counted(result_blocks(result, job=session.job, tool=name, quality=quality))
        if small and name == "status" and not any(isinstance(b, ImageContent) for b in blocks):
            blocks = [*blocks, TextContent(type="text", text=self.budget.line())]
        return blocks

    def declared_for(self, name: str, session: Session) -> Listed:
        """The tool *name* as the brain of *session* declares it; calls are checked against it."""
        key = (name, session.box.variant)
        if key not in self.own:
            self.own[key] = served_listing(name, session.box.variant)
        return self.own[key]

    def install(self, session: Session) -> tuple[str, bool]:
        """Hold *session* and list the tools of :data:`SERVED` its toolbox has that none listed yet.

        Returns its name, and whether the list grew; another brain's extra arguments widen the
        listing."""
        name = self.brains.add(session)
        before = union_facts(self.variants) if self.variants else None
        self.variants.append(session.box.variant)
        facts = union_facts(self.variants)
        grew = False
        for tool in session.box.tools:
            if tool.__name__ not in self.listing or facts != before:
                self.listing[tool.__name__] = served_listing(tool.__name__, facts)
                grew = True
        return name, grew

    async def show_stack(self, page: int, brain: str = "") -> list[ContentBlock]:
        """:data:`SHOW_STACK`."""
        try:
            session = self.brains.pick(brain)
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        if not session.pages:
            quality = ANTIGRAVITY_JPEG_QUALITY if self.antigravity else JPEG_QUALITY
            session.pages = await to_thread.run_sync(opening_pages, session, quality)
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
        return self.counted(blocks)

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
        quality = ANTIGRAVITY_JPEG_QUALITY if self.antigravity else JPEG_QUALITY
        return await to_thread.run_sync(
            opened_reply, session, name, len(self.brains.held) - 1, quality
        )

    async def tell_tools_changed(self) -> None:
        """Tell the host the tool list grew; a call outside a host's request has no host to tell."""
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
    harness: str = "",
) -> Door:
    """The door."""
    door = Door(spec_for, atlas_loader=atlas_loader, sessions=sessions, harness=harness)
    if folder is not None:
        door.install(
            open_folder(os.path.abspath(os.path.expanduser(folder)), spec_for, atlas_loader)
        )
    return door


def serve(spec_for: Callable[[str], JobSpec], folder: str | None = None, harness: str = "") -> None:
    """Run the server over stdio until the host disconnects.

    The protocol gets private duplicates of stdout and stdin
    (:func:`langslice.mcp.stdio.protocol_input`): what libraries print lands on stderr, and on
    Windows a module loaded while the protocol waits on the process's own stdin never finishes
    loading."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    sys.stdout.flush()
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with redirect_stdout(sys.stderr), protocol_input() as host_input:
        sessions: dict[str, Session] = {}
        door = build_server(spec_for, folder, sessions=sessions, harness=harness)
        try:
            anyio.run(_run_stdio, door.server, wire, host_input)
        finally:
            for session in sessions.values():
                session.close()


def initialization_options(server: Server[Any, Any]) -> InitializationOptions:
    """What the server tells the host when it connects, with ``tools.listChanged`` advertised."""
    return server.create_initialization_options(NotificationOptions(tools_changed=True))


async def _run_stdio(server: Server[Any, Any], wire: FileIO, host_input: BinaryIO) -> None:
    text = TextIOWrapper(wire, encoding="utf-8", newline="\n", write_through=True)
    out = anyio.wrap_file(text)
    source = anyio.wrap_file(TextIOWrapper(host_input, encoding="utf-8", errors="replace"))
    streams = stdio_server(stdin=source, stdout=out)
    async with streams as (read_stream, write_stream):
        await server.run(read_stream, write_stream, initialization_options(server))
