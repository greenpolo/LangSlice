"""The tool pipeline: what every tool call goes through, in order.

A door (the built-in agent, MCP, the agent CLI, the library) calls a tool
as a plain function with the tool's declared signature and description
(:func:`declared_tool`); a plugin's tool is one more such function. Each
call becomes a :class:`ToolCall` and runs through :data:`TOOL_STEPS`
(:func:`run_call`): each step's part before the body in the order below,
then the tool's body, then each step's part after the body in reverse
order.

``_answer_crashes``
    After: a call that crashed (a step's or the body's exception that is
    no refusal) is answered with the refusal its exception makes (``INTERNAL``,
    the exception's class name and text its message), where the box answers
    crashes (MCP's);
    elsewhere it is raised to the door.
``_answer_busy``
    After: a call that waited out the job folder's write lock (another
    writer held it past the timeout) is answered ``BUSY`` with the lock's
    message, on every door; nothing was written.
``_hold_job``
    The job held as the tool needs it, so calls the agent makes together run
    together: a write runs whole under the job folder's write lock, the
    state first brought up to date; reads run side by side and see the
    state as it stands, never waiting for another process's writer; a long
    tool (a fit) only syncs, computes outside the lock beside the other
    calls and takes the lock itself to apply, re-checking its sections.
``_log_events``
    ``tool_start`` to the observers before; ``tool_end`` after, with the
    pictures the call saved and whether it failed. A crash is sent as the
    refusal its exception makes and raised on; an observer's failure never
    changes the call.
``_announce_work``
    After: the reply opens with the notices of the background work (a fit)
    finished since the last reply, each announced once, its
    pictures after the reply's own.
``_save_pictures``
    After: the reply's pictures numbered at once and saved in the job
    folder with their layers in the background, their numbers listed under
    ``pictures``. A reply that lists ``pictures`` already was saved by its
    operation (``look``, ``zoom``, the change tools).
``_name_registrations`` (writes)
    After: the registrations the write left, named.
``_clear_stale_deformations`` (writes)
    After: the deformations whose linear placement changed, dropped in the
    same undo step (so ``undo`` restores both) and listed under
    ``deformation_cleared``.
``_answer_refusals``
    A refusal raised by a later step or the body becomes the reply, the
    tools' one conversion of a refusal, so the steps above see a reply. It
    sits inside ``_clear_stale_deformations``, so a refused write still runs
    the sweep, which finds nothing changed.
``_strict_arguments``
    Before: unknown or misplaced arguments refused against the signature
    the model sees: stray top-level names (ADK and MCP drop them before a
    tool runs) and stray keys inside typed-dict arguments.
``_opening_gate`` (writes)
    Before: a write refused while an opening page is unread (MCP).
``_size_pictures``
    The picture size the call asked for (``resolution``, where the run
    offers it) held while the body runs, so every picture the call draws
    takes it, whichever tool draws it; a size outside the allowed range is
    clamped and the reply says so under ``resolution_note``.

Tools report data: no advice, no interpretation, no strategy in any reply.
Their pictures are under ``TOOL_MEDIA_PARTS_KEY``: plain PIL images, or
:class:`~langslice.core.pictures.drawn.Drawn` pictures that say what they
show; each door packages them (ADK message parts, MCP content blocks, file
paths).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import uuid
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from langslice.core.pictures.drawn import Drawn, drawn_of
from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.pictures.opening import DEFAULT_IMAGE_LIMIT
from langslice.core.pictures.sizes import AUTO_RESOLUTION, asked_edge, clamp_resolution
from langslice.core.refusal import (
    FAILED_STATUSES,
    RefusalCode,
    Refused,
    ReplyStatus,
)
from langslice.job.folder.lock import JobBusy
from langslice.job.job import Job
from langslice.job.pictures import PICTURE_FILE, captured
from langslice.job.settings.tool_table import (
    Group,
    Kind,
    ToolDef,
)
from langslice.tools.arguments import argument_refusal
from langslice.tools.descriptions.description import PICTURE_SIZE_NAME, DescriptionFacts
from langslice.tools.descriptions.render import declare
from langslice.tools.events import (
    LiveCallback,
    call_id,
    plain,
    reply_status,
    target_ids,
)

if TYPE_CHECKING:
    from langslice.tools.run import Run


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Verb:
    """One tool: its name, its operation, read or write, its task group, and
    the rest of its :class:`~langslice.job.settings.tool_table.ToolDef`."""

    name: str
    function: Callable[..., Any]
    kind: Kind
    group: Group
    tool: ToolDef
    limits: Mapping[str, int] = field(default_factory=dict)

    @property
    def long(self) -> bool:
        """A long verb computes outside the job's write lock and takes it
        only to apply, re-checking each section's inputs (``tools.stale``);
        every other verb runs whole under the lock (the doors hold it)."""
        return self.tool.long

    @property
    def scripting(self) -> bool:
        """A scripting verb is offered by the doors a script or a coding agent
        uses (the agent CLI, the library) and never to a model through the
        agent tools or MCP (:func:`enabled` with ``scripting``)."""
        return self.tool.scripting

    @property
    def host_tool(self) -> bool:
        """A host tool does what the program hosting an MCP agent already does
        with its own tools (reading the job folder's files): MCP leaves it
        out (:func:`enabled` with ``host_reads_files``) and only LangSlice's
        own agent gets it."""
        return self.tool.host_tool


@dataclass
class ToolBox:
    """The tools of one run over its job, and what only the tools keep.

    The job holds the state, undo and redo, the checkpoint, the submit
    gates and the background work; the toolbox
    holds the tools, the submission, the opening-read gate and what every
    call's steps share (the observers, the verbs).
    """

    job: Job
    variant: DescriptionFacts
    tools: list[Callable[..., object]] = field(default_factory=list)
    submission: dict[str, Any] = field(default_factory=dict)
    max_view_edge: int = DEFAULT_IMAGE_LIMIT[0]
    opening_unread: set[int] | None = None
    plugins: list[dict[str, Any]] = field(default_factory=list)
    run: Run | None = None
    verbs: Mapping[str, Verb] = field(default_factory=dict[str, Verb])
    door: str = "agent"
    observers: tuple[LiveCallback, ...] = ()
    answers_crashes: bool = False

    @property
    def names(self) -> list[str]:
        """Return the tools' names, in the order they are declared."""
        return [tool.__name__ for tool in self.tools]

    def require_opening(self, pages: int) -> None:
        """Arm the opening-read gate: refuse writes until each page is read.

        Armed once per toolbox; a host that already read the pages is not
        asked again.

        Parameters
        ----------
        pages
            How many opening pages the host delivers.
        """
        if self.opening_unread is None:
            self.opening_unread = set(range(1, int(pages) + 1))

    def opening_read(self, page: int) -> None:
        """Mark an opening page as read.

        Parameters
        ----------
        page
            The page the host fetched, from 1.
        """
        if self.opening_unread is not None:
            self.opening_unread.discard(int(page))

    def notify(self, event: dict[str, Any]) -> None:
        """Send an event to every observer, skipping one that fails.

        Parameters
        ----------
        event
            A call's ``tool_start`` or ``tool_end`` event.
        """
        for observer in self.observers:
            try:
                observer(event)
            except Exception:
                logger.warning("Tool execution observer failed", exc_info=True)

    def opening_refusal(self) -> Refused | None:
        """Return the opening-read gate's refusal.

        Returns
        -------
        Refused or None
            ``PRECONDITION`` with the unread pages, or None when the gate
            is open.
        """
        if not self.opening_unread:
            return None
        pages = sorted(self.opening_unread)
        calls = ", ".join(f"show_stack(page={page})" for page in pages)
        return Refused(
            RefusalCode.PRECONDITION,
            f"Read every opening page before the first write: {calls}"
            " (the pictures of the stack the job statement asks for); "
            "nothing was written.",
            status=ReplyStatus.REFUSED,
            pages=pages,
        )


@dataclass(eq=False)
class ToolCall:
    """One call of one tool on its way through :data:`TOOL_STEPS`.

    The steps read the call and set its reply; a step that refuses the
    call before the body leaves the body unrun.
    """

    name: str
    declared: Callable[..., object]
    box: ToolBox
    args: tuple[object, ...]
    kwargs: dict[str, object]
    reply: object = None
    pictures: list[str] = field(default_factory=list[str])

    @property
    def verb(self) -> Verb:
        """Return what the tool is: read or write, long or not."""
        return self.box.verbs[self.name]

    def bound(self) -> inspect.BoundArguments:
        """Bind the arguments to the declaration and fill the defaults.

        Returns
        -------
        inspect.BoundArguments
            Every declared argument by name, ADK's ``tool_context`` among
            them when the tool takes it.

        Raises
        ------
        TypeError
            When the arguments do not bind to the declared signature.
        """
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
        call.reply = Refused.from_exception(error).payload()


@contextlib.contextmanager
def _answer_busy(call: ToolCall) -> Generator[None]:
    """Answer a write lock that timed out with ``BUSY``."""
    try:
        yield
    except JobBusy as busy:
        call.reply = Refused(RefusalCode.BUSY, str(busy)).payload()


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
        crash = Refused.from_exception(error).payload()
        end = {"kind": "tool_end", **fields, "failed": True, "response": crash}
        box.notify(end)
        raise
    call.pictures = [str(item.folder / PICTURE_FILE) for item in saved]
    response = plain(call.reply)
    failed = reply_status(response) in FAILED_STATUSES
    end = {"kind": "tool_end", **fields, "failed": failed}
    box.notify({**end, "response": response, "views": call.pictures})


@contextlib.contextmanager
def _announce_work(call: ToolCall) -> Generator[None]:
    """Open the reply with the notices of the work finished since the last.

    The work this call started is left out: its notice comes with a later
    reply, as the call's own reply says, however soon it finishes.
    """
    started = call.box.job.background.started()
    yield
    reply = call.reply
    if isinstance(reply, dict):
        fields = cast("dict[str, Any]", reply)
        call.reply = with_notices(call.box.job, fields, among=started)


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
    mark = len(call.box.job.undo.registered)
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
    except Refused as refused:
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
        raise Refused(RefusalCode.BAD_ARGUMENT, "resolution is a whole number of pixels.") from None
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
    Step(_announce_work),
    Step(_save_pictures),
    Step(_name_registrations, writes_only=True),
    Step(_clear_stale_deformations, writes_only=True),
    Step(_answer_refusals),
    Step(_strict_arguments),
    Step(_opening_gate, writes_only=True),
    Step(_size_pictures),
)


def run_call(call: ToolCall) -> object:
    """Run a call through every step that applies to it, then its body.

    Parameters
    ----------
    call
        The call, as the tool's door made it.

    Returns
    -------
    object
        The reply, as the steps left it.
    """
    writes = call.verb.kind == "write"
    with contextlib.ExitStack() as entered:
        for step in TOOL_STEPS:
            if writes or not step.writes_only:
                entered.enter_context(step.around(call))
        call.reply = call.declared(*call.args, **call.kwargs)
    return call.reply


def declared_tool(name: str, body: Callable[..., object], box: ToolBox) -> Callable[..., object]:
    """Return a tool body as a declared tool whose calls run the pipeline.

    Parameters
    ----------
    name
        The tool's name; its declaration in the box's variant gives the
        signature and the description ADK and FastMCP read.
    body
        The tool's body, taking every declared argument by name.
    box
        The toolbox the tool belongs to.

    Returns
    -------
    callable
        The tool: each call is a :class:`ToolCall` through
        :func:`run_call`.
    """
    declared = declare(name, body, box.variant)

    @functools.wraps(declared)
    def tool(*args: object, **kwargs: object) -> object:
        return run_call(ToolCall(name, declared, box, args, kwargs))

    return tool


def _new_pictures(reply: object) -> list[Drawn]:
    """Return the pictures a reply carries that no operation saved yet, each
    with what it shows (nothing known of a plain image)."""
    if not isinstance(reply, dict):
        return []
    fields = cast("dict[str, object]", reply)
    media = fields.get(TOOL_MEDIA_PARTS_KEY)
    if "pictures" in fields or not isinstance(media, list):
        return []
    items = cast("list[object]", media)
    return [held for held in map(drawn_of, items) if held is not None]


def registrations_named(job: Job, reply: object, mark: int) -> object:
    """Name the registrations a write left that its reply's rows do not show.

    Parameters
    ----------
    job
        The job the write was made in.
    reply
        The write's reply; a reply with a ``registration`` of its own keeps
        it.
    mark
        ``len(job.undo.registered)`` before the write.

    Returns
    -------
    object
        The reply, with ``registration`` ``{section: number}``: the
        registrations this thread's writes left since *mark*, less the ones
        its status rows (``changed``, ``rows``) show.
    """
    left = job.undo.registered_since(mark)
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


def with_notices(job: Job, result: dict[str, Any], *, among: int | None = None) -> dict[str, Any]:
    """*result* opened with the notices of the background work finished
    since they were last handed out (with *among*, of the first *among*
    pieces started only), the work's pictures after its own."""
    finished = job.background.notices(among=among)
    if not finished:
        return result
    media = list(result.get(TOOL_MEDIA_PARTS_KEY) or [])
    listed = list(result.get("pictures") or [])
    for work in finished:
        captions = list(work.captions) + [""] * len(work.pictures)
        for number, image, text in zip(work.pictures, work.images, captions, strict=False):
            media.append(image)
            listed.append(
                {
                    "id": number,
                    "work": work.id,
                    **({"caption": text} if text else {}),
                }
            )
    notices = [
        *result.get("background", ()),
        *(work.notice for work in finished),
    ]
    out = {"background": notices, **result}
    out["background"] = notices
    if listed:
        out["pictures"] = listed
    if media:
        out[TOOL_MEDIA_PARTS_KEY] = media
    return out


def work_pictures(job: Job, reply: object, *, start: int) -> list[dict[str, object]]:
    """Return the saved pictures of the background work a reply announces.

    Parameters
    ----------
    job
        The job whose picture store holds them.
    reply
        The reply; its ``pictures`` entries with a ``work`` are the work's.
    start
        The index of the first, after the call's own pictures.

    Returns
    -------
    list of dict
        One artifact per picture on disk: ``path``, ``kind``, ``index``,
        ``label``.
    """
    out: list[dict[str, object]] = []
    if not isinstance(reply, dict):
        return out
    fields = cast("dict[str, object]", reply)
    entries = cast("list[object]", fields.get("pictures") or [])
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        picture = cast("dict[str, object]", entry)
        work = picture.get("work")
        if not work:
            continue
        number = cast("int", picture["id"])
        record = job.views.lookup(int(number))
        if record is None or not record.path:
            continue
        path = Path(job.layout.resolve(record.path)) / PICTURE_FILE
        if path.exists():
            label = f"{work} ({record.mode or record.tool})"
            out.append(
                {
                    "path": str(path),
                    "kind": "view",
                    "index": start + len(out),
                    "label": label,
                }
            )
    return out
