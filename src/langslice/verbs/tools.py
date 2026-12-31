"""Every tool, and the one wrapper each call of a tool goes through.

A tool is a function of the run (:class:`~langslice.job.run.Run`) and its arguments: its
docstring is its description, as ``help(job.TOOL)`` and the MCP listing show it, and its
signature less ``run`` is its arguments. :class:`Tools` binds every tool to one job. Each call
holds the job as the tool needs it, writes ``tool_start`` and ``tool_end`` to
``logs/events.jsonl``, saves the pictures it draws, drops the deformations a write left stale,
and answers a refusal with its payload.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import uuid
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.pictures.picture import Picture, picture_of
from langslice.core.pictures.sizes import (
    AUTO_RESOLUTION,
    MAX_IMAGES_PER_CALL,
    asked_edge,
    clamp_resolution,
    resolution_level,
)
from langslice.core.refusal import FAILED_STATUSES, RefusedError
from langslice.job.job import Job
from langslice.job.run import Run
from langslice.job.views import PICTURE_FILE
from langslice.verbs.arguments import argument_refusal
from langslice.verbs.events import EventLog, plain, reply_status, target_ids
from langslice.verbs.export_maps import export_maps
from langslice.verbs.landmark_triangulation import landmark_triangulation
from langslice.verbs.look import look
from langslice.verbs.machine import machine
from langslice.verbs.mark_damage import mark_damage
from langslice.verbs.review_comments import review_comments
from langslice.verbs.set_landmarks import set_landmarks
from langslice.verbs.status import status
from langslice.verbs.submit import submit
from langslice.verbs.zoom import zoom

logger = logging.getLogger(__name__)

PICTURE_SIZE = "resolution"

FIXED_SIZE = "resolution was not used: this job's pictures are one size (image_resolution {level})."


@dataclass(frozen=True)
class Tool:
    """One tool: its body, and whether it writes the job.

    A ``long`` tool computes outside the job's write block and enters it only to apply,
    re-checking each section's inputs (``langslice.job.stale``); every other tool runs whole
    inside a read or a write block.
    """

    body: Callable[..., object]
    writes: bool = False
    long: bool = False

    @property
    def name(self) -> str:
        return self.body.__name__

    @functools.cached_property
    def signature(self) -> inspect.Signature:
        """The tool's arguments: the body's, less ``run``."""
        whole = inspect.signature(self.body, eval_str=True)
        return whole.replace(parameters=list(whole.parameters.values())[1:])

    @property
    def doc(self) -> str:
        return inspect.getdoc(self.body) or ""

    @property
    def summary(self) -> str:
        """The description's first sentence line."""
        return self.doc.split("\n\n", 1)[0].replace("\n", " ").strip()

    def declared(self) -> Callable[..., object]:
        """A function of the tool's name, description and arguments, for whatever reads them."""

        def declared(*_args: object, **_kwargs: object) -> object:
            raise TypeError(f"{self.name} is called through Tools.call")

        declared.__name__ = declared.__qualname__ = self.name
        declared.__doc__ = self.doc
        declared.__dict__["__signature__"] = self.signature
        return declared


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(look),
        Tool(zoom),
        Tool(status),
        Tool(machine),
        Tool(review_comments),
        Tool(mark_damage, writes=True),
        Tool(set_landmarks, writes=True),
        Tool(landmark_triangulation, writes=True),
        Tool(submit, writes=True),
        Tool(export_maps, long=True),
    )
}


SERVED = ("look", "zoom", "status")
"""The tools the MCP door serves besides its own ``start_job`` and ``show_stack``: the reading
tools. Every write is a script's."""


@dataclass
class Tools:
    """Every tool over one run of one job, each call logged under *door* (``mcp`` or
    ``library``). With ``answers`` a refusal or a crash is answered with its refusal's payload
    (the MCP door, whose host must get a reply); otherwise it raises, as in a script.
    """

    run: Run
    door: str
    answers: bool = False
    event_log: EventLog = field(init=False)

    def __post_init__(self) -> None:
        self.event_log = EventLog(self.run.job, self.door)

    @property
    def job(self) -> Job:
        return self.run.job

    def call(self, name: str, /, *args: object, **kwargs: object) -> object:
        """Run tool *name* with *args* and *kwargs*; its reply."""
        tool = TOOLS[name]
        try:
            with self._holding(tool):
                return self._logged(tool, args, kwargs)
        except RefusedError as refused:
            if not self.answers:
                raise
            return refused.payload()
        except Exception as error:
            if not self.answers:
                raise
            logger.exception("Tool %s failed", name)
            return RefusedError.from_exception(error).payload()

    def _holding(self, tool: Tool) -> contextlib.AbstractContextManager[object]:
        """The job held as *tool* needs it: a long tool waits for writes in progress and then
        holds nothing, since it enters a write block only when it applies."""
        job = self.job
        if tool.long:
            with job.reading():
                pass
            return contextlib.nullcontext()
        return job.writing() if tool.writes else job.reading()

    def _notify(self, event: dict[str, Any]) -> None:
        try:
            self.event_log(event)
        except Exception:
            logger.warning("Could not log the tool event", exc_info=True)

    def _logged(self, tool: Tool, args: tuple[object, ...], kwargs: dict[str, object]) -> object:
        given = _given(tool, args, kwargs)
        fields: dict[str, Any] = {"name": tool.name, "execution_id": uuid.uuid4().hex}
        try:
            fields.update(
                args=plain(given), target_ids=target_ids(self.job.state, tool.name, given)
            )
        except Exception:
            logger.warning("Tool execution metadata unavailable", exc_info=True)
            fields.update(args={}, target_ids=[])
        self._notify({"kind": "tool_start", **fields})
        try:
            reply = self._drawn(tool, given)
        except Exception as error:
            crash = RefusedError.from_exception(error).payload()
            self._notify({"kind": "tool_end", **fields, "failed": True, "response": crash})
            raise
        response = plain(reply)
        self._notify(
            {
                "kind": "tool_end",
                **fields,
                "failed": reply_status(response) in FAILED_STATUSES,
                "response": response,
                "views": _saved_paths(self.job, response),
            }
        )
        return reply

    def _drawn(self, tool: Tool, given: dict[str, object]) -> object:
        job = self.job
        reply = self._answered(tool, given)
        pictures = _new_pictures(reply)
        if pictures and isinstance(reply, dict):
            try:
                saved = job.views.write(tool=tool.name, pictures=pictures, arguments=plain(given))
            except OSError:
                logger.warning("Could not save the pictures of %s", tool.name, exc_info=True)
                saved = []
            cast("dict[str, object]", reply)["pictures"] = [
                {"id": picture.number, **({"caption": picture.caption} if picture.caption else {})}
                for picture in saved
            ]
        if tool.writes:
            cleared = job.clear_stale_deformations()
            if cleared and isinstance(reply, dict):
                cast("dict[str, object]", reply)["deformation_cleared"] = cleared
        return reply

    def _answered(self, tool: Tool, given: dict[str, object]) -> object:
        """The body's reply; a refusal raised, or answered with its payload (``answers``)."""
        try:
            refusal = argument_refusal(tool.declared(), given)
            if refusal is not None:
                raise refusal
            try:
                bound = tool.signature.bind(**given)
            except TypeError as wrong:
                raise RefusedError(f"{tool.name}: {wrong}") from None
            bound.apply_defaults()
            with self._sized(given.get(PICTURE_SIZE)) as note:
                reply = tool.body(self.run, **bound.arguments)
            if note and isinstance(reply, dict):
                cast("dict[str, object]", reply).setdefault("resolution_note", note)
            return reply
        except RefusedError as refused:
            if not self.answers:
                raise
            return refused.payload()

    @contextlib.contextmanager
    def _sized(self, asked: object) -> Generator[str]:
        """Hold the picture size a call asked for while its body draws; the note when the size
        was clamped."""
        if not asked:
            yield ""
            return
        if self.run.level != AUTO_RESOLUTION:
            yield FIXED_SIZE.format(level=self.run.level)
            return
        try:
            edge, note = clamp_resolution(cast("float | str", asked), self.run.max_view_edge)
        except (TypeError, ValueError):
            raise RefusedError("resolution is a whole number of pixels.") from None
        with asked_edge(edge):
            yield note


def _given(tool: Tool, args: tuple[object, ...], kwargs: Mapping[str, object]) -> dict[str, object]:
    """*args* and *kwargs* by name, with the defaults of the arguments not given."""
    names = list(tool.signature.parameters)
    given: dict[str, object] = {**dict(zip(names, args, strict=False)), **kwargs}
    for name, parameter in tool.signature.parameters.items():
        if name not in given and parameter.default is not inspect.Parameter.empty:
            given[name] = parameter.default
    return given


def _new_pictures(reply: object) -> list[Picture]:
    """The pictures a reply carries that no operation saved yet, each with what it shows."""
    if not isinstance(reply, dict):
        return []
    fields = cast("dict[str, object]", reply)
    media = fields.get(TOOL_MEDIA_PARTS_KEY)
    if "pictures" in fields or not isinstance(media, list):
        return []
    items = cast("list[object]", media)
    return [held for held in map(picture_of, items) if held is not None and held.number is None]


def _saved_paths(job: Job, response: object) -> list[str]:
    """The ``view.jpg`` of every saved picture *response* lists (``pictures`` and ``tiled``)."""
    if not isinstance(response, dict):
        return []
    fields = cast("dict[str, object]", response)
    listed = [fields.get("pictures"), fields.get("tiled")]
    numbers = [
        entry.get("id")
        for entries in listed
        if isinstance(entries, list)
        for entry in cast("list[object]", entries)
        if isinstance(entry, dict)
    ]
    records = [job.views.lookup(number) for number in numbers if isinstance(number, int)]
    return [
        str(job.layout.resolve(record.path) / PICTURE_FILE)
        for record in records
        if record is not None and record.path
    ]


def tools_for(job: Job, *, max_view_edge: int, door: str, capped: bool) -> Tools:
    """The tools over *job* for *door*. A *capped* door (MCP) draws at most
    :data:`MAX_IMAGES_PER_CALL` pictures a call at the run's picture size; an uncapped one (a
    script) draws all of them, each sized as the call asks."""
    workspace = job.workspace
    if workspace is None:
        raise ValueError("tools_for: the job has no workspace")
    job.picture_cap = MAX_IMAGES_PER_CALL if capped else None
    run = Run(
        job=job,
        workspace=workspace,
        spec=job.spec,
        max_view_edge=max_view_edge,
        submission={},
        level=resolution_level(workspace) if capped else AUTO_RESOLUTION,
    )
    return Tools(run, door, answers=capped)
