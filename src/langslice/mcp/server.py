"""LangSlice's reading tools for MCP hosts: ``start_job``, ``show_stack``, ``look`` and
``status`` over every brain the server holds. Every write is a script's.

Antigravity refuses a request whose inline images pass 25,165,824 bytes and never drops old
ones, so on that host pictures are smaller JPEGs and the door says how much of its budget it has
sent."""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout, suppress
from dataclasses import dataclass, field
from functools import partial
from io import FileIO, TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, BinaryIO, cast

import anyio
from anyio import to_thread
from mcp.server.lowlevel.server import NotificationOptions, Server
from mcp.server.stdio import stdio_server
from mcp.types import ContentBlock, ImageContent, TextContent, Tool, ToolAnnotations
from pydantic import BaseModel, BeforeValidator, ConfigDict, JsonValue, ValidationError

from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.pictures.opening import CLAUDE_MAX_VIEW_EDGE
from langslice.core.pictures.picture import JPEG_QUALITY, Picture
from langslice.core.pictures.requests import DEFAULT_EDGE_PX, MAX_IMAGES_PER_CALL
from langslice.core.refusal import RefusedError
from langslice.core.stack.status import Angles, StatusRow
from langslice.job.folder.layout import JOB_DIRNAME
from langslice.job.folder.opening import NoJob, find, read_spec
from langslice.job.looking.look import LookMode
from langslice.job.project import safe_name
from langslice.job.settings.spec import absolute_path
from langslice.mcp.pages import opening_pages, result_blocks, save_page
from langslice.verbs.events import tool_call
from langslice.verbs.handle import CuttingAngles, JobHandle, LookReply, StatusReply, Warp, create
from langslice.verbs.prompt import untouched

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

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
ANTIGRAVITY_JPEG_QUALITY = 75
BUDGET_BYTES = 24 * 1024 * 1024
ANTIGRAVITY_NAMES = frozenset({"antigravity", "agy"})
STDIN = 0


def is_antigravity(client_name: str) -> bool:
    """Whether an MCP ``clientInfo.name`` is Antigravity's (``agy``, ``antigravity-client``...)."""
    return any(part in ANTIGRAVITY_NAMES for part in re.split(r"[^a-z0-9]+", client_name.lower()))


def _as_text(value: object) -> object:
    """A whole number sent where a filename belongs, as text, so the refusal names filenames."""
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else value


def _parsed(value: object) -> object:
    """JSON text sent where a list or an object belongs, read; a null in an object is not given."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, dict):
        given = cast("dict[str, object]", value)
        return {k: v for k, v in given.items() if v is not None}
    return value


Names = Annotated[list[Annotated[str, BeforeValidator(_as_text)]], BeforeValidator(_parsed)]
Numbers = Annotated[list[float], BeforeValidator(_parsed)]
Texts = Annotated[list[str], BeforeValidator(_parsed)]


class StatusArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brain: str = ""


class LookArguments(StatusArguments):
    """``look``'s arguments: :meth:`JobHandle.look`'s, and ``brain``; one left at its default
    is not passed on."""

    mode: LookMode
    sections: Names = []
    positions_mm: Numbers = []
    images: Texts = []
    atlas_layers: Texts = []
    atlas_opacity: float = 0.5
    warp: Warp = "applied"
    resolution: int = 0
    depth: int = OVERLAY_DEPTH
    cutting_angles: Annotated[CuttingAngles | None, BeforeValidator(_parsed)] = None
    zoom: Numbers = []
    region: str = ""


class StartArguments(BaseModel):
    image_folder: str = ""


class PageArguments(BaseModel):
    page: int
    brain: str = ""


def _untitled(schema: JsonValue) -> JsonValue:
    if isinstance(schema, dict):
        return {k: _untitled(v) for k, v in schema.items() if k != "title"}
    return [_untitled(v) for v in schema] if isinstance(schema, list) else schema


def _listed(name: str, description: str, model: type[BaseModel], *, read_only: bool) -> Tool:
    schema = {
        key: _untitled(value)
        for key, value in model.model_json_schema().items()
        if key not in ("additionalProperties", "description", "title")
    }
    hint = ToolAnnotations(readOnlyHint=True) if read_only else None
    return Tool(name=name, description=description, inputSchema=schema, annotations=hint)


def _served(name: str, model: type[BaseModel]) -> Tool:
    doc = inspect.getdoc(getattr(JobHandle, name)) or ""
    return _listed(name, f"{doc}\n\nbrain: {BRAIN}", model, read_only=True)


TOOLS: dict[str, Tool] = {
    "start_job": _listed("start_job", START_JOB, StartArguments, read_only=False),
    "show_stack": _listed("show_stack", SHOW_STACK, PageArguments, read_only=True),
    "look": _served("look", LookArguments),
    "status": _served("status", StatusArguments),
}


@dataclass
class Session:
    """One open brain as this door holds it: its job and its opening pages."""

    handle: JobHandle
    pages: list[list[ContentBlock]] = field(default_factory=list[list[ContentBlock]])


def open_folder(path: str, atlas_loader: Callable[[str], BrainAtlas] | None) -> Session:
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
    """The brains a server holds, by name, in the order opened."""

    def __init__(self, held: dict[str, Session]) -> None:
        self.held = held

    def named(self, folder: str) -> Session | None:
        """The open brain whose job folder or image folder is *folder*."""
        wanted = os.path.normcase(absolute_path(folder))
        for session in self.held.values():
            places = (session.handle.workspace.image_folder, str(session.handle.job.folder))
            if wanted in (os.path.normcase(absolute_path(place)) for place in places):
                return session
        return None

    def add(self, session: Session) -> str:
        """Hold *session* under its folder's name (its images' folder's for ``langslice/``),
        made safe as a project names a brain and numbered when taken; the name."""
        folder = Path(session.handle.job.folder)
        if folder.name == JOB_DIRNAME:
            folder = Path(session.handle.workspace.image_folder)
        base = safe_name(folder.name)
        name, number = base, 2
        while name in self.held:
            name, number = f"{base}-{number}", number + 1
        self.held[name] = session
        return name

    def pick(self, brain: str) -> Session:
        """The open brain *brain* names, or the only one open; refused when ambiguous or not
        open."""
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


class ToolFailedError(Exception):
    """A call the door could not run; the host reads the message as the error result."""


def _shortened(value: object, names: Mapping[str, str]) -> JsonValue:
    """*value* as JSON the agent reads: each filename its short name, numbers rounded."""
    if isinstance(value, dict):
        given = cast("dict[object, object]", value)
        return {names.get(str(k), str(k)): _shortened(v, names) for k, v in given.items()}
    if isinstance(value, (list, tuple)):
        return [_shortened(item, names) for item in cast("Sequence[object]", value)]
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, float):
        return round(value, DECIMALS)
    return value if value is None or isinstance(value, (bool, int)) else str(value)


def refusal_blocks(
    refusal: RefusedError, names: Mapping[str, str] | None = None
) -> list[ContentBlock]:
    """A refusal as a tool's reply: its status, message and facts."""
    payload = _shortened(refusal.payload(), names or {})
    return [TextContent(type="text", text=json.dumps(payload))]


def _angles(angles: Angles) -> dict[str, JsonValue]:
    return {"pitch": angles["pitch"], "yaw": angles["yaw"]}


def agent_row(row: StatusRow) -> dict[str, JsonValue]:
    """A status row as the agent reads it: what is not a default, each transform and
    deformation by kind only (the overlay shows whether it sits right)."""
    angles, transform = row["cutting_angles_deg"], row["transform"]
    deformation, landmarks = row["deformation"], row["landmarks"]
    regions: list[JsonValue] = list(row["damaged_regions"])
    shown: dict[str, JsonValue] = {
        "id": row["id"],
        "position_mm": row["position_mm"],
        "position_source": None if row["position_source"] == "written" else row["position_source"],
        "delta_to_next_mm": row["delta_to_next_mm"],
        "flip": row["flip"] or None,
        "rotation_deg": row["rotation_deg"] or None,
        "cutting_angles_deg": None if angles is None else _angles(angles),
        "damaged_regions": regions or None,
        "damaged": (row["damaged"] and not regions) or None,
        "damage_by_user": row["damage_by_user"] or None,
        "transform": None if transform is None else transform.get("kind") or None,
        "deformation": None if deformation is None else deformation["method"],
        "landmarks": None
        if landmarks is None
        else {"total": landmarks["total"], "stale": landmarks["stale"]},
    }
    return {key: value for key, value in shown.items() if value is not None}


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


def answered(
    handle: JobHandle, name: str, arguments: Mapping[str, object], *, small: bool
) -> tuple[dict[str, JsonValue], Sequence[Picture]]:
    """``status`` or ``look`` (on Antigravity, *small*, at half the default size) answered."""
    if name == "status":
        StatusArguments.model_validate(arguments)
        return status_body(handle, handle.status()), ()
    given = LookArguments.model_validate(arguments)
    options = given.model_dump(exclude_defaults=True, exclude={"brain", "mode", "sections"})
    if small and not given.resolution:
        options["resolution"] = DEFAULT_EDGE_PX // 2
    looked = handle.look(given.mode, given.sections, **options)
    return look_body(looked), looked.pictures


class Door:
    """The MCP door: a low-level MCP server over every brain it holds.

    Every tool is listed from the start, so a host that never refreshes its list sees them, and
    one called before ``start_job`` is refused naming it. Each call runs in a worker thread.
    """

    def __init__(
        self,
        *,
        atlas_loader: Callable[[str], BrainAtlas] | None = None,
        sessions: dict[str, Session] | None = None,
        harness: str = "",
    ) -> None:
        self.harness = harness
        self.atlas_loader = atlas_loader
        self.brains = Brains({} if sessions is None else sessions)
        self.client = ""
        self.sent_bytes = 0
        self.server: Server[object, object] = Server(SERVER_NAME, instructions=INSTRUCTIONS)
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
        with suppress(LookupError):
            params = self.server.request_context.session.client_params
            self.client = self.client if params is None else params.clientInfo.name
        return is_antigravity(self.client)

    def counted(self, blocks: list[ContentBlock], *, line: bool = False) -> list[ContentBlock]:
        """*blocks* with their picture bytes added to the session's total, and on Antigravity a
        last line saying how much of its budget that is (with *line* even without pictures)."""
        sent = sum(len(block.data) * 3 // 4 for block in blocks if isinstance(block, ImageContent))
        self.sent_bytes += sent
        if not ((sent or line) and self.antigravity):
            return blocks
        total = self.sent_bytes
        said = (
            f"Picture budget: {total / 1048576:.1f} of {BUDGET_BYTES // 1048576} MB used "
            f"({total * 100 // BUDGET_BYTES}%); pictures you open yourself count too."
        )
        return [*blocks, TextContent(type="text", text=said)]

    async def call_tool(self, name: str, arguments: dict[str, object]) -> list[ContentBlock]:
        """Run tool *name*; ``ToolFailedError`` for a tool not listed."""
        match name:
            case "start_job":
                return await self.start_job(str(arguments.get("image_folder") or ""))
            case "show_stack":
                return await self.show_stack(arguments)
            case "look" | "status":
                return await self.served(name, arguments)
            case _:
                raise ToolFailedError(f"Unknown tool: {name}")

    async def served(self, name: str, arguments: dict[str, object]) -> list[ContentBlock]:
        """``look`` or ``status`` on the brain the call names."""
        try:
            handle = self.brains.pick(str(arguments.get("brain") or "")).handle
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        names = handle.job.state.short_names()
        small = self.antigravity

        def invoke() -> list[ContentBlock]:
            try:
                body, pictures = answered(handle, name, arguments, small=small)
            except ValidationError as error:
                said = "; ".join(
                    f"{'.'.join(str(p) for p in problem['loc']) or '(top level)'}: {problem['msg']}"
                    for problem in error.errors()
                )
                refusal = RefusedError(f"{name}: {said}. Nothing was done.")
                with suppress(RefusedError), tool_call(handle.job, "mcp", name, [], arguments):
                    raise refusal from None
                return refusal_blocks(refusal, names)
            except RefusedError as refusal:
                return refusal_blocks(refusal, names)
            except Exception as error:
                logger.exception("Tool %s failed", name)
                return refusal_blocks(RefusedError(f"{type(error).__name__}: {error}"), names)
            lean = {key: _shortened(value, names) for key, value in body.items()}
            quality = ANTIGRAVITY_JPEG_QUALITY if small else JPEG_QUALITY
            return result_blocks(handle.job, lean, pictures, quality=quality)

        blocks = await to_thread.run_sync(invoke)
        return self.counted(blocks, line=name == "status")

    async def _pages(self, session: Session) -> list[list[ContentBlock]]:
        if not session.pages:
            quality = ANTIGRAVITY_JPEG_QUALITY if self.antigravity else JPEG_QUALITY
            session.pages = await to_thread.run_sync(opening_pages, session.handle, quality)
        return session.pages

    async def show_stack(self, arguments: Mapping[str, object]) -> list[ContentBlock]:
        """:data:`SHOW_STACK`."""
        try:
            given = PageArguments.model_validate(arguments)
        except ValidationError as error:
            raise ToolFailedError(f"Error executing tool show_stack: {error}") from error
        try:
            session = self.brains.pick(given.brain)
        except RefusedError as refusal:
            return refusal_blocks(refusal)
        pages = await self._pages(session)
        with tool_call(session.handle.job, "mcp", "show_stack", [], given.model_dump()):
            if not 1 <= given.page <= len(pages):
                raise ToolFailedError(
                    f"Error executing tool show_stack: page must be between 1 and {len(pages)}"
                )
            blocks = pages[given.page - 1]
            save_page(session.handle.job, given.page, blocks)
        return self.counted(blocks)

    async def start_job(self, image_folder: str) -> list[ContentBlock]:
        """:data:`START_JOB`: open a brain the launch message names."""
        if not image_folder:
            return refusal_blocks(
                RefusedError("Name a brain's folder: start_job(image_folder=...).")
            )
        wanted = absolute_path(image_folder)
        session = self.brains.named(wanted)
        if session is None:
            try:
                session = await to_thread.run_sync(partial(open_folder, wanted, self.atlas_loader))
            except NoJob as exc:
                return refusal_blocks(RefusedError(str(exc)))
            self.brains.add(session)
        name = next(key for key, held in self.brains.held.items() if held is session)
        with tool_call(session.handle.job, "mcp", "start_job", [], {"image_folder": image_folder}):
            pages = len(await self._pages(session))
        brains = len(self.brains.held)
        shown = "page 1" if pages == 1 else f"pages 1 to {pages}"
        naming = f'brain="{name}", ' if brains > 1 else ""
        held = (
            f' {brains} brains are open: pass brain="{name}" to every tool.' if brains > 1 else ""
        )
        count = len(session.handle.job.state.slices)
        text = (
            f"Brain {name} opened: {session.handle.job.folder}. {count} sections. The opening is "
            f"show_stack({naming}page) {shown}.{held}"
        )
        return [TextContent(type="text", text=text)]


def build_server(
    folder: str | None = None,
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    sessions: dict[str, Session] | None = None,
    harness: str = "",
) -> Door:
    """The door, holding the brain in *folder* when one is given."""
    door = Door(atlas_loader=atlas_loader, sessions=sessions, harness=harness)
    if folder is not None:
        door.brains.add(open_folder(absolute_path(folder), atlas_loader))
    return door


@contextmanager
def protocol_input() -> Generator[BinaryIO]:
    """Hold the host's input for the protocol alone while the block runs, yielded unbuffered;
    the process's own stdin reads the null device meanwhile (on Windows a module loaded while
    the protocol waits on the process's stdin never finishes loading)."""
    saved = os.dup(STDIN)
    wire = os.fdopen(os.dup(saved), "rb", buffering=0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, STDIN)
    os.close(null)
    try:
        yield wire
    finally:
        os.dup2(saved, STDIN)
        os.close(saved)


def serve(folder: str | None = None, harness: str = "") -> None:
    """Run the server over stdio until the host disconnects. The protocol gets private
    duplicates of stdout and stdin: what libraries print lands on stderr."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    sys.stdout.flush()
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with redirect_stdout(sys.stderr), protocol_input() as host_input:
        anyio.run(_run_stdio, build_server(folder, harness=harness).server, wire, host_input)


async def _run_stdio(server: Server[object, object], wire: FileIO, host_input: BinaryIO) -> None:
    text = TextIOWrapper(wire, encoding="utf-8", newline="\n", write_through=True)
    out = anyio.wrap_file(text)
    source = anyio.wrap_file(TextIOWrapper(host_input, encoding="utf-8", errors="replace"))
    async with stdio_server(stdin=source, stdout=out) as (read_stream, write_stream):
        options = server.create_initialization_options(NotificationOptions(tools_changed=True))
        await server.run(read_stream, write_stream, options)
