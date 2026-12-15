"""The tool pipeline: what every tool call goes through, in order."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import uuid
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.pictures.opening import DEFAULT_IMAGE_LIMIT
from langslice.core.pictures.picture import Picture, picture_of
from langslice.core.pictures.sizes import AUTO_RESOLUTION, asked_edge, clamp_resolution
from langslice.core.refusal import (
    FAILED_STATUSES,
    RefusalCode,
    RefusedError,
    ReplyStatus,
)
from langslice.job.folder.lock import JobBusy
from langslice.job.job import Job
from langslice.job.settings.tool_table import (
    Group,
    Kind,
    ToolDef,
)
from langslice.job.views import PICTURE_FILE, captured
from langslice.verbs.arguments import argument_refusal
from langslice.verbs.descriptions.description import PICTURE_SIZE_NAME, DescriptionFacts
from langslice.verbs.descriptions.render import declare
from langslice.verbs.events import (
    LiveCallback,
    call_id,
    plain,
    reply_status,
    target_ids,
)

if TYPE_CHECKING:
    from langslice.job.run import Run


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Verb:
    """One tool: its name, read or write, its task group and the rest of its ``ToolDef``."""

    name: str
    kind: Kind
    group: Group
    tool: ToolDef

    @property
    def long(self) -> bool:
        """A long verb computes outside the job's write lock and takes it only to apply, re-checking
        each section's inputs (``tools.stale``); every other verb runs whole under the lock.
        """
        return self.tool.long

    @property
    def scripting(self) -> bool:
        """A scripting verb is offered to a script or a coding agent, never to a model."""
        return self.tool.scripting


@dataclass
class ToolBox:
    """The tools of one run over its job, and what only the tools keep: the submission, the
    opening-read gate, the observers and the verbs.
    """

    job: Job
    variant: DescriptionFacts
    tools: list[Callable[..., object]] = field(default_factory=list)
    submission: dict[str, Any] = field(default_factory=dict)
    max_view_edge: int = DEFAULT_IMAGE_LIMIT[0]
    opening_unread: set[int] | None = None
    run: Run | None = None
    verbs: Mapping[str, Verb] = field(default_factory=dict[str, Verb])
    door: str = "agent"
    observers: tuple[LiveCallback, ...] = ()
    answers_crashes: bool = False

    @property
    def names(self) -> list[str]:
        return [tool.__name__ for tool in self.tools]

    def require_opening(self, pages: int) -> None:
        """Arm the opening-read gate once per toolbox: writes are refused until *pages* are read."""
        if self.opening_unread is None:
            self.opening_unread = set(range(1, int(pages) + 1))

    def opening_read(self, page: int) -> None:
        """Mark opening page *page* (from 1) as read."""
        if self.opening_unread is not None:
            self.opening_unread.discard(int(page))

    def notify(self, event: dict[str, Any]) -> None:
        """Send *event* to every observer, skipping one that fails."""
        for observer in self.observers:
            try:
                observer(event)
            except Exception:
                logger.warning("Tool execution observer failed", exc_info=True)

    def opening_refusal(self) -> RefusedError | None:
        """The gate's ``PRECONDITION`` refusal naming unread pages, or None when open."""
        if not self.opening_unread:
            return None
        pages = sorted(self.opening_unread)
        calls = ", ".join(f"show_stack(page={page})" for page in pages)
        return RefusedError(
            RefusalCode.PRECONDITION,
            f"Read every opening page before the first write: {calls}"
            " (the pictures of the stack the job statement asks for); "
            "nothing was written.",
            status=ReplyStatus.REFUSED,
            pages=pages,
        )


@dataclass(eq=False)
class ToolCall:
    """One call of one tool on its way through :data:`TOOL_STEPS`."""

    name: str
    declared: Callable[..., object]
    box: ToolBox
    args: tuple[object, ...]
    kwargs: dict[str, object]
    reply: object = None
    pictures: list[str] = field(default_factory=list[str])

    @property
    def verb(self) -> Verb:
        return self.box.verbs[self.name]

    def bound(self) -> inspect.BoundArguments:
        """Bind the arguments to the declaration and fill the defaults."""
        signature = inspect.signature(self.declared)
        bound = signature.bind(*self.args, **self.kwargs)
        bound.apply_defaults()
        return bound


@contextlib.contextmanager
def _answer_crashes(call: ToolCall) -> Generator[None]:
    """Answer a crash with its exception's refusal, or raise it on."""
    try:
        yield
    except Exception as error:
        if not call.box.answers_crashes:
            raise
        logger.exception("Tool %s failed", call.name)
        call.reply = RefusedError.from_exception(error).payload()


@contextlib.contextmanager
def _answer_busy(call: ToolCall) -> Generator[None]:
    """Answer a write lock that timed out with ``BUSY``."""
    try:
        yield
    except JobBusy as busy:
        call.reply = RefusedError(RefusalCode.BUSY, str(busy)).payload()


@contextlib.contextmanager
def _hold_job(call: ToolCall) -> Generator[None]:
    """Hold the job as the tool needs it, beside the other calls."""
    job = call.box.job
    with job.acting(call.name):
        if call.verb.long:
            with job.reading():
                pass
            yield
        elif call.verb.kind == "read":
            with job.reading():
                yield
        else:
            with job.writing():
                yield


@contextlib.contextmanager
def _log_events(call: ToolCall) -> Generator[None]:
    """Send ``tool_start`` before the call and ``tool_end`` after it."""
    box = call.box
    fields: dict[str, Any] = {
        "name": call.name,
        "execution_id": uuid.uuid4().hex,
    }
    try:
        arguments: dict[str, object] = dict(call.bound().arguments)
        context = arguments.pop("tool_context", None)
        fields.update(
            id=call_id(context),
            args=plain(arguments),
            target_ids=target_ids(box.job.state, call.name, arguments),
        )
    except Exception:
        logger.warning("Tool execution metadata unavailable", exc_info=True)
        fields.update(id=None, args={}, target_ids=[])
    box.notify({"kind": "tool_start", **fields})
    try:
        with captured() as saved:
            yield
    except Exception as error:
        crash = RefusedError.from_exception(error).payload()
        end = {"kind": "tool_end", **fields, "failed": True, "response": crash}
        box.notify(end)
        raise
    call.pictures = [str(item.folder / PICTURE_FILE) for item in saved]
    response = plain(call.reply)
    failed = reply_status(response) in FAILED_STATUSES
    end = {"kind": "tool_end", **fields, "failed": failed}
    box.notify({**end, "response": response, "views": call.pictures})


@contextlib.contextmanager
def _save_pictures(call: ToolCall) -> Generator[None]:
    """Save the pictures the reply carries and list their numbers."""
    job = call.box.job
    run = call.box.run
    atlas_of = None
    if run is not None:
        atlas_of = functools.partial(getattr, run.workspace, "atlas")
    with job.views.shown(call.name, atlas_of=atlas_of) as shown:
        yield
        pictures = _new_pictures(call.reply)
        if pictures:
            try:
                arguments: dict[str, object] = dict(call.bound().arguments)
            except TypeError:
                arguments = dict(call.kwargs)
            context = arguments.pop("tool_context", None)
            shown.show(pictures, arguments=plain(arguments), call_id=call_id(context))
    reply = call.reply
    if shown.numbers and isinstance(reply, dict):
        captions = shown.captions or [None] * len(shown.numbers)
        listed: list[dict[str, object]] = []
        for number, text in zip(shown.numbers, captions, strict=False):
            caption = {"caption": text} if text else {}
            listed.append({"id": number, **caption})
        fields = cast("dict[str, object]", reply)
        fields["pictures"] = listed


@contextlib.contextmanager
def _name_registrations(call: ToolCall) -> Generator[None]:
    """Name the registration each section the write changed now holds."""
    mark = len(call.box.job.journal.registered)
    yield
    call.reply = registrations_named(call.box.job, call.reply, mark)


@contextlib.contextmanager
def _clear_stale_deformations(call: ToolCall) -> Generator[None]:
    """Drop the deformations whose linear placement the write changed."""
    yield
    cleared = call.box.job.clear_stale_deformations()
    reply = call.reply
    if cleared and isinstance(reply, dict):
        fields = cast("dict[str, object]", reply)
        fields["deformation_cleared"] = cleared


@contextlib.contextmanager
def _answer_refusals(call: ToolCall) -> Generator[None]:
    """Answer a refusal raised by a later step or the body with its reply."""
    try:
        yield
    except RefusedError as refused:
        call.reply = refused.payload()


@contextlib.contextmanager
def _strict_arguments(call: ToolCall) -> Generator[None]:
    """Refuse unknown or misplaced arguments before the tool runs."""
    names = list(inspect.signature(call.declared).parameters)
    given = {**dict(zip(names, call.args, strict=False)), **call.kwargs}
    refusal = argument_refusal(call.declared, given)
    if refusal is not None:
        raise refusal
    yield


@contextlib.contextmanager
def _opening_gate(call: ToolCall) -> Generator[None]:
    """Refuse a write while some opening page is unread (MCP's gate)."""
    refusal = call.box.opening_refusal()
    if refusal is not None:
        raise refusal
    yield


StepFunction = Callable[[ToolCall], contextlib.AbstractContextManager[None]]


@dataclass(frozen=True)
class Step:
    """One step of :data:`TOOL_STEPS`, and the calls it runs for."""

    around: StepFunction
    writes_only: bool = False


@contextlib.contextmanager
def _size_pictures(call: ToolCall) -> Generator[None]:
    """Hold the picture size the call asked for while its body draws."""
    run = call.box.run
    try:
        asked = call.bound().arguments.get(PICTURE_SIZE_NAME)
    except TypeError:
        asked = call.kwargs.get(PICTURE_SIZE_NAME)
    if run is None or run.level != AUTO_RESOLUTION or not asked:
        yield
        return
    try:
        edge, note = clamp_resolution(cast("float | str", asked), call.box.max_view_edge)
    except (TypeError, ValueError):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, "resolution is a whole number of pixels."
        ) from None
    with asked_edge(edge):
        yield
    reply = call.reply
    if note and isinstance(reply, dict):
        fields = cast("dict[str, object]", reply)
        fields.setdefault("resolution_note", note)


TOOL_STEPS: tuple[Step, ...] = (
    Step(_answer_crashes),
    Step(_answer_busy),
    Step(_hold_job),
    Step(_log_events),
    Step(_save_pictures),
    Step(_name_registrations, writes_only=True),
    Step(_clear_stale_deformations, writes_only=True),
    Step(_answer_refusals),
    Step(_strict_arguments),
    Step(_opening_gate, writes_only=True),
    Step(_size_pictures),
)


def run_call(call: ToolCall) -> object:
    """Run a call through every step that applies to it, then its body; return the reply."""
    writes = call.verb.kind == "write"
    with contextlib.ExitStack() as entered:
        for step in TOOL_STEPS:
            if writes or not step.writes_only:
                entered.enter_context(step.around(call))
        call.reply = call.declared(*call.args, **call.kwargs)
    return call.reply


def declared_tool(name: str, body: Callable[..., object], box: ToolBox) -> Callable[..., object]:
    """A tool body as a declared tool whose calls run the pipeline."""
    declared = declare(name, body, box.variant)

    @functools.wraps(declared)
    def tool(*args: object, **kwargs: object) -> object:
        return run_call(ToolCall(name, declared, box, args, kwargs))

    return tool


def _new_pictures(reply: object) -> list[Picture]:
    """The pictures a reply carries that no operation saved yet, each with what it shows."""
    if not isinstance(reply, dict):
        return []
    fields = cast("dict[str, object]", reply)
    media = fields.get(TOOL_MEDIA_PARTS_KEY)
    if "pictures" in fields or not isinstance(media, list):
        return []
    items = cast("list[object]", media)
    return [held for held in map(picture_of, items) if held is not None]


def registrations_named(job: Job, reply: object, mark: int) -> object:
    """The reply with ``registration`` ``{section: number}`` for the registrations this thread's
    writes left since *mark* (``len(job.journal.registered)``) that its status rows do not show.
    """
    left = job.journal.registered_since(mark)
    if not left or not isinstance(reply, dict):
        return reply
    fields = cast("dict[str, object]", reply)
    if "registration" in fields:
        return fields
    in_rows: dict[object, object] = {}
    for key in ("changed", "rows"):
        rows = cast("list[object]", fields.get(key) or [])
        for row in rows:
            if isinstance(row, dict):
                columns = cast("dict[str, object]", row)
                in_rows[columns.get("id")] = columns.get("registration")
    named = {section: number for section, number in left.items() if in_rows.get(section) != number}
    if named:
        fields["registration"] = named
    return fields
