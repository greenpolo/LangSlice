"""LangSlice's reading tools for MCP hosts: ``start_job``, ``show_stack``, ``look`` and
``status`` over every brain the server holds. Every write is a script's."""

from __future__ import annotations

import inspect
import json
import logging
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, redirect_stdout, suppress
from dataclasses import dataclass, field
from functools import partial
from io import FileIO, TextIOWrapper
from pathlib import Path
from typing import Annotated, Any, BinaryIO

import anyio
from anyio import to_thread
from mcp.server.lowlevel.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import ContentBlock, ImageContent, TextContent, Tool, ToolAnnotations
from pydantic import BaseModel, BeforeValidator, ConfigDict, JsonValue, ValidationError

from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.pictures.jpeg import JPEG_QUALITY
from langslice.core.pictures.opening import CLAUDE_MAX_VIEW_EDGE
from langslice.core.pictures.sizes import MAX_IMAGES_PER_CALL, asked_edge, picture_edge
from langslice.core.refusal import RefusedError
from langslice.core.stack.status import Angles, StatusRow
from langslice.job.folder.layout import JOB_DIRNAME
from langslice.job.folder.opening import NoJob, find, read_spec
from langslice.job.looking.look import LookMode
from langslice.job.project import safe_name
from langslice.mcp.budget import ANTIGRAVITY_JPEG_QUALITY, PictureBudget, is_antigravity
from langslice.mcp.pages import opening_pages, result_blocks, save_page, save_reply
from langslice.mcp.stdio import protocol_input
from langslice.verbs.events import tool_call
from langslice.verbs.handle import (
    DEFAULT_ATLAS_OPACITY,
    CuttingAngles,
    JobHandle,
    LookReply,
    StatusReply,
    Warp,
    create,
)
from langslice.verbs.prompt import untouched

logger = logging.getLogger(__name__)

SERVER_NAME = "langslice"
START_JOB = (
    "Open a brain named in the message that launched you, by its folder; call it once for "
    "each of your brains. Its show_stack pages show the whole stack."
)
BRAIN = (
    "The brain this call acts on, by the name start_job's reply gives it; needed once more "
    "than one brain is open."
)
INSTRUCTIONS = (
    "LangSlice places histology sections in a brain atlas. Your brains come in the message "
    "that launched you: call `start_job` with each brain's folder first. These tools read; "
    "every write, and `job.submit(...)` that finishes a brain, is made in a script."
)
SHOW_STACK = (
    "Read a brain's opening-picture page (1-based): the whole stack, a page at a time.\n\n"
    f"brain: {BRAIN}"
)
DECIMALS = 3


def _as_text(value: object) -> object:
    """A whole number sent where a section's filename belongs, as its text, so the refusal says
    sections are named by filename."""
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else value


def _parsed(value: object) -> object:
    """JSON text sent where a list or an object belongs, read; a null inside an object is a key
    not given."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, dict):
        return {key: item for key, item in value.items() if item is not None}
    return value


Names = Annotated[list[Annotated[str, BeforeValidator(_as_text)]], BeforeValidator(_parsed)]
Numbers = Annotated[list[float], BeforeValidator(_parsed)]
Texts = Annotated[list[str], BeforeValidator(_parsed)]


class StatusArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brain: str = ""


class LookArguments(StatusArguments):
    """``look``'s arguments: :meth:`JobHandle.look`'s, and ``brain``."""

    mode: LookMode
    sections: Names = []
    positions_mm: Numbers = []
    images: Texts = []
    atlas_layers: Texts = []
    atlas_opacity: float = DEFAULT_ATLAS_OPACITY
    warp: Warp = "applied"
    resolution: int = 0
    depth: int = OVERLAY_DEPTH
    cutting_angles: Annotated[CuttingAngles | None, BeforeValidator(_parsed)] = None
    zoom: Numbers = []
    region: str = ""


def _untitled(schema: object) -> Any:
    """*schema* without its ``title`` keys, at every depth."""
    if isinstance(schema, dict):
        return {key: _untitled(value) for key, value in schema.items() if key != "title"}
    if isinstance(schema, list):
        return [_untitled(value) for value in schema]
    return schema


def _listed(name: str, description: str, model: type[BaseModel], read_only: bool | None) -> Tool:
    schema = _untitled(model.model_json_schema())
    schema.pop("additionalProperties", None)
    schema.pop("description", None)
    hint = None if read_only is None else ToolAnnotations(readOnlyHint=read_only)
    return Tool(name=name, description=description, inputSchema=schema, annotations=hint)


class StartArguments(BaseModel):
    image_folder: str = ""


class PageArguments(BaseModel):
    page: int
    brain: str = ""


def _served(name: str, model: type[BaseModel]) -> Tool:
    doc = inspect.getdoc(getattr(JobHandle, name)) or ""
    return _listed(name, f"{doc}\n\nbrain: {BRAIN}", model, read_only=True)


TOOLS: dict[str, Tool] = {
    "start_job": _listed("start_job", START_JOB, StartArguments, None),
    "show_stack": _listed("show_stack", SHOW_STACK, PageArguments, True),
    "look": _served("look", LookArguments),
    "status": _served("status", StatusArguments),
}


@dataclass
class Session:
    """One open brain as this door holds it: its job and its opening pages."""

    handle: JobHandle
    pages: list[list[ContentBlock]] = field(default_factory=list[list[ContentBlock]])

    def close(self) -> None:
        self.handle.close()


def brain_name(session: Session) -> str:
    """The name a brain goes by: its folder's name, or its images' folder's, made safe as a
    project names a brain (:func:`~langslice.job.project.safe_name`)."""
    folder = Path(session.handle.job.folder)
    named = Path(session.handle.workspace.image_folder) if folder.name == JOB_DIRNAME else folder
    return safe_name(named.name)


def open_folder(path: str, atlas_loader: Callable[[str], Any] | None) -> Session:
    """The brain of the folder the host names, an image folder or its job folder, capped at
    Claude's pictures; ``NoJob``, saying how to make one, for a folder without a job."""
    folder = find(path)
    handle = create(
        read_spec(folder),
        folder=folder,
        atlas_loader=atlas_loader,
        door="mcp",
        max_view_edge=CLAUDE_MAX_VIEW_EDGE,
    )
    handle.job.picture_cap = MAX_IMAGES_PER_CALL
    return Session(handle)


class Brains:
    """The brains a server holds, by name (:func:`brain_name`), in the order opened."""

    def __init__(self, held: dict[str, Session]) -> None:
        self.held = held

    def named(self, folder: str) -> Session | None:
        """The open brain whose job folder or image folder is *folder*."""
        wanted = os.path.normcase(os.path.abspath(folder))
        for session in self.held.values():
            handle = session.handle
            places = (handle.workspace.image_folder, str(handle.job.folder))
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
        """The open brain *brain* names, or the only one open; refused when it is ambiguous or
        not open."""
        if not self.held:
            raise RefusedError("Open a brain first: start_job(image_folder=...).")
        if brain:
            found = self.held.get(brain) or self.named(brain)
            if found is None:
                raise RefusedError(f"No open brain {brain!r}. Open: {', '.join(self.held)}.")
            return found
        if len(self.held) > 1:
            raise RefusedError(
                f"Several brains are open ({', '.join(self.held)}): say which with brain=."
            )
        return next(iter(self.held.values()))


class ToolFailed(Exception):
    """A call the door could not run; the host reads the message as the error result."""


def _shortened(value: object, names: Mapping[str, str]) -> JsonValue:
    """*value* as JSON the agent reads: each filename its short name, numbers rounded."""
    if isinstance(value, dict):
        return {names.get(str(k), str(k)): _shortened(v, names) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shortened(item, names) for item in value]
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, float):
        return round(value, DECIMALS)
    if value is None or isinstance(value, (bool, int)):
        return value
    return str(value)


def refusal_blocks(
    refusal: RefusedError, names: Mapping[str, str] | None = None
) -> list[ContentBlock]:
    """A refusal as a tool's reply: its status, message and facts."""
    payload = _shortened(refusal.payload(), names or {})
    return [TextContent(type="text", text=json.dumps(payload))]


def _invalid(name: str, error: ValidationError) -> RefusedError:
    said = "; ".join(
        f"{'.'.join(str(part) for part in problem['loc']) or '(top level)'}: {problem['msg']}"
        for problem in error.errors()
    )
    return RefusedError(f"{name}: {said}. Nothing was done.")


def _angles(angles: Angles) -> dict[str, JsonValue]:
    return {"pitch": angles["pitch"], "yaw": angles["yaw"]}


def agent_row(row: StatusRow) -> dict[str, JsonValue]:
    """A status row as the agent reads it: what is not a default, each transform and
    deformation by kind only (the overlay shows whether it sits right)."""
    out: dict[str, JsonValue] = {"id": row["id"], "position_mm": row["position_mm"]}
    if row["position_source"] != "written":
        out["position_source"] = row["position_source"]
    if row["delta_to_next_mm"] is not None:
        out["delta_to_next_mm"] = row["delta_to_next_mm"]
    if row["flip"]:
        out["flip"] = True
    if row["rotation_deg"]:
        out["rotation_deg"] = row["rotation_deg"]
    if row["cutting_angles_deg"] is not None:
        out["cutting_angles_deg"] = _angles(row["cutting_angles_deg"])
    if row["damaged_regions"]:
        out["damaged_regions"] = list(row["damaged_regions"])
    elif row["damaged"]:
        out["damaged"] = True
    if row["damage_by_user"]:
        out["damage_by_user"] = True
    transform, deformation = row["transform"], row["deformation"]
    if transform is not None and transform.get("kind"):
        out["transform"] = transform.get("kind")
    if deformation is not None:
        out["deformation"] = deformation["method"]
    if row["landmarks"] is not None:
        out["landmarks"] = {"total": row["landmarks"]["total"], "stale": row["landmarks"]["stale"]}
    return out


def status_body(handle: JobHandle, reply: StatusReply) -> dict[str, JsonValue]:
    """``status``'s answer: the rows, or while nothing is placed one line saying so."""
    body: dict[str, JsonValue] = {"rows": [agent_row(row) for row in reply.rows]}
    state = handle.job.state
    if untouched(state):
        count = len(state.slices)
        body = {"note": f"{count} sections, none placed yet (all at their starting positions)."}
    angles = reply.cutting_angles_deg
    body["cutting_angles_deg"] = angles if isinstance(angles, str) else _angles(angles)
    body["interval_breaks"] = list(reply.interval_breaks)
    body["raw_channels"] = _shortened(reply.raw_channels, {})
    return body


def look_body(reply: LookReply) -> dict[str, JsonValue]:
    """``look``'s answer: the pictures' numbers, those left out and how to get them, the
    failures and the size note."""
    body: dict[str, JsonValue] = {}
    if reply.resolution_note:
        body["resolution_note"] = reply.resolution_note
    body["pictures"] = [{"id": picture.number} for picture in reply.pictures]
    if reply.not_shown:
        body["not_shown"] = [
            {
                "mode": item.mode,
                "sections": list(item.sections),
                **({"positions_mm": [item.position_mm]} if item.position_mm is not None else {}),
                "how": item.how,
            }
            for item in reply.not_shown
        ]
    if reply.render_failed:
        body["render_failed"] = [dict(item) for item in reply.render_failed]
    body["images_attached"] = len(reply.pictures)
    return body


class Door:
    """The MCP door: a low-level MCP server over every brain it holds.

    Every tool is listed from the start, so a host that never refreshes its list sees them, and
    one called before ``start_job`` is refused naming it. Each call runs in a worker thread.
    """

    def __init__(
        self,
        *,
        atlas_loader: Callable[[str], Any] | None = None,
        sessions: dict[str, Session] | None = None,
        harness: str = "",
    ) -> None:
        self.harness = harness
        self.atlas_loader = atlas_loader
        self.brains = Brains({} if sessions is None else sessions)
        self.client = ""
        self.budget = PictureBudget()
        self.server: Server[Any, Any] = Server(SERVER_NAME, instructions=INSTRUCTIONS)
        self.server.list_tools()(self.list_tools)
        self.server.call_tool(validate_input=False)(self.call_tool)

    async def list_tools(self) -> list[Tool]:
        return list(TOOLS.values())

    @property
    def antigravity(self) -> bool:
        """Whether the host is Antigravity: ``--harness antigravity``, or the
        ``clientInfo.name`` it sent at ``initialize``."""
        if is_antigravity(self.harness):
            return True
        try:
            params = self.server.request_context.session.client_params
        except LookupError:
            params = None
        if params is not None:
            self.client = params.clientInfo.name
        return is_antigravity(self.client)

    @property
    def quality(self) -> int:
        return ANTIGRAVITY_JPEG_QUALITY if self.antigravity else JPEG_QUALITY

    def counted(self, blocks: list[ContentBlock]) -> list[ContentBlock]:
        """*blocks* with their picture bytes added to the session's total, and on Antigravity a
        last line saying how much of its budget that is."""
        sent = sum(len(block.data) * 3 // 4 for block in blocks if isinstance(block, ImageContent))
        self.budget.add(sent)
        if sent and self.antigravity:
            blocks = [*blocks, TextContent(type="text", text=self.budget.line())]
        return blocks

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> list[ContentBlock]:
        """Run tool *name*; ``ToolFailed`` for a tool not listed."""
        match name:
            case "start_job":
                return await self.start_job(str(arguments.get("image_folder") or ""))
            case "show_stack":
                return await self.show_stack(arguments)
            case "look" | "status":
                return await self.served(name, arguments)
            case _:
                raise ToolFailed(f"Unknown tool: {name}")

    async def served(self, name: str, arguments: dict[str, Any]) -> list[ContentBlock]:
        """``look`` or ``status`` on the brain the call names."""
        try:
            session = self.brains.pick(str(arguments.get("brain") or ""))
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        handle = session.handle
        names = handle.job.state.short_names()
        small = self.antigravity
        quality = self.quality

        def invoke() -> list[ContentBlock]:
            try:
                if name == "status":
                    StatusArguments.model_validate(arguments)
                    status = handle.status()
                    body, pictures = status_body(handle, status), ()
                else:
                    given = LookArguments.model_validate(arguments)
                    with self._halved(small and not given.resolution):
                        looked = handle.look(**given.model_dump(exclude={"brain"}))
                    body, pictures = look_body(looked), looked.pictures
            except ValidationError as error:
                refusal = _invalid(name, error)
                with suppress(RefusedError), tool_call(handle.job, "mcp", name, [], arguments):
                    raise refusal from None
                return refusal_blocks(refusal, names)
            except RefusedError as refusal:
                return refusal_blocks(refusal, names)
            except Exception as error:
                logger.exception("Tool %s failed", name)
                return refusal_blocks(RefusedError(f"{type(error).__name__}: {error}"), names)
            save_reply(handle.job.layout, name, json.dumps(body, default=str, indent=1))
            lean = _shortened(body, names)
            assert isinstance(lean, dict)
            return result_blocks(handle.job, lean, pictures, quality=quality)

        blocks = self.counted(await to_thread.run_sync(invoke))
        if small and name == "status":
            blocks = [*blocks, TextContent(type="text", text=self.budget.line())]
        return blocks

    @contextmanager
    def _halved(self, halve: bool) -> Iterator[None]:
        """On Antigravity, a call that asks for no size draws at half the default."""
        if not halve:
            yield
            return
        with asked_edge(picture_edge() // 2):
            yield

    async def show_stack(self, arguments: Mapping[str, Any]) -> list[ContentBlock]:
        """:data:`SHOW_STACK`."""
        try:
            given = PageArguments.model_validate(arguments)
        except ValidationError as error:
            raise ToolFailed(f"Error executing tool show_stack: {error}") from error
        try:
            session = self.brains.pick(given.brain)
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        if not session.pages:
            session.pages = await to_thread.run_sync(opening_pages, session, self.quality)
        count = len(session.pages)
        page = given.page
        with tool_call(session.handle.job, "mcp", "show_stack", [], given.model_dump()):
            if not 1 <= page <= count:
                raise ToolFailed(
                    f"Error executing tool show_stack: page must be between 1 and {count}"
                )
            blocks = session.pages[page - 1]
            save_page(session, page, blocks)
        return self.counted(blocks)

    async def start_job(self, image_folder: str) -> list[ContentBlock]:
        """:data:`START_JOB`: open a brain the launch message names."""
        if not image_folder:
            return refusal_blocks(
                RefusedError("Name a brain's folder: start_job(image_folder=...).")
            )
        wanted = os.path.abspath(os.path.expanduser(image_folder))
        session = self.brains.named(wanted)
        if session is None:
            try:
                session = await to_thread.run_sync(partial(open_folder, wanted, self.atlas_loader))
            except NoJob as exc:
                return refusal_blocks(RefusedError(str(exc)))
            self.brains.add(session)
        name = next(key for key, held in self.brains.held.items() if held is session)
        with tool_call(session.handle.job, "mcp", "start_job", [], {"image_folder": image_folder}):
            if not session.pages:
                session.pages = await to_thread.run_sync(opening_pages, session, self.quality)
        pages = len(session.pages)
        others = len(self.brains.held) - 1
        shown = "page 1" if pages == 1 else f"pages 1 to {pages}"
        naming = f'brain="{name}", ' if others else ""
        held = (
            f' {others + 1} brains are open: pass brain="{name}" to every tool for this one.'
            if others
            else ""
        )
        count = len(session.handle.job.state.in_order())
        text = (
            f"Brain {name} opened: {session.handle.job.folder}. {count} sections. The opening is "
            f"show_stack({naming}page) {shown}.{held}"
        )
        return [TextContent(type="text", text=text)]


def build_server(
    folder: str | None = None,
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    sessions: dict[str, Session] | None = None,
    harness: str = "",
) -> Door:
    """The door, holding the brain in *folder* when one is given."""
    door = Door(atlas_loader=atlas_loader, sessions=sessions, harness=harness)
    if folder is not None:
        door.brains.add(open_folder(os.path.abspath(os.path.expanduser(folder)), atlas_loader))
    return door


def serve(folder: str | None = None, harness: str = "") -> None:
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
        door = build_server(folder, sessions=sessions, harness=harness)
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
