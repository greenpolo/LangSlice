"""Every picture the model was shown, saved in the job folder with its layers.

Per picture, one folder ``<seq>_<tool>[_<mode>]`` (``seq`` zero-padded, one
number per picture across the job's life):

- ``view.jpg`` — the exact JPEG bytes the model received (the doors' one
  encoding, :func:`langslice.core.pictures.jpeg.encode_jpeg`, applied to the
  same picture; a door that sends its own bytes, the opening, hands them over);
- for a placement picture (a section on its physical canvas), lossless layers
  on the same pixel grid (:mod:`langslice.core.pictures.layers`):
  ``labels.tif`` (atlas ids, uint32, deflate-compressed) and ``borders.png``
  (the drawn borders' coverage, 8-bit);
- ``view.json`` — the tool, call, arguments, sections and mode, the picture's
  size and, for a placement picture, its frame: plane, µm/px, placement,
  ``pixel_to_atlas_um`` (BrainGlobe µm, atlas axis order) and the applied
  deformation's folder (relative to the job folder).
  :func:`langslice.core.pictures.layers.coordinate_map` turns it into a
  per-pixel atlas coordinate map on demand. It also holds the picture's
  ``caption``, its ``step`` (the history depth when it was saved) and its
  ``recipe`` (``{"renderer": name, "args": {...}}``, enough to redraw it; None
  when the caller gave none).

A picture of one section goes under ``sections/<name>/views/``, one of
several (or none: an atlas section) under ``views/``. ``views.jsonl`` at the
top of the job folder lists every saved picture, one line each, appended in
order, with the same ``caption``, ``step`` and ``recipe`` (each left out of
a line while None).

Every picture can be looked up by its ``seq``: :meth:`ViewStore.lookup` and
:meth:`ViewStore.latest` read the index (:class:`PictureRecord`);
:class:`DiscardedViews` (a dry run) keeps the same index in memory, with the
newest pictures themselves, for the life of the process. Every picture is a
:class:`~langslice.core.pictures.picture.Picture`, which says what it shows.

Saving never touches what the doors send and never slows a tool: the tool
thread only numbers the pictures and queues them; one background thread per
store encodes and writes, in order, and ends when the queue is empty.
:meth:`ViewStore.flush` waits for it (the job calls it at submit, results and
close; the library after every verb; :func:`flush_all` runs at interpreter
exit, through :func:`at_exit`, while the writer can still start the threads
its encoders use). A failed write is logged and skipped; it never reaches a
tool.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import importlib
import json
import logging
import queue
import re
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from langslice.core.pictures.jpeg import encode_jpeg
from langslice.core.pictures.layers import picture_layers
from langslice.core.pictures.picture import VIEW_FILE, Picture
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import retried

VIEWS_COUNTER = "views.seq"
NUMBERING_TIMEOUT_S = 30.0

logger = logging.getLogger(__name__)

VIEW_FORMAT_VERSION = 1
PICTURE_FILE = "view.jpg"
LABELS_FILE = "labels.tif"
BORDERS_FILE = "borders.png"

_NAME_PART = re.compile(r"[^a-zA-Z0-9_]+")

_STORES: weakref.WeakSet[ViewStore] = weakref.WeakSet()
_CAPTURES: contextvars.ContextVar[tuple[list[Saved], ...]] = contextvars.ContextVar(
    "langslice_view_captures", default=()
)


@dataclass(frozen=True)
class Saved:
    """One queued picture: its folder (absolute) and whether it gets layers."""

    folder: Path
    name: str
    layers: bool
    sections: tuple[str, ...] = ()
    mode: str | None = None
    index: int = 0
    seq: int = 0
    view_kind: str = "view"

    def files(self) -> list[tuple[Path, str]]:
        """``(path, kind)`` of every file the picture's folder will hold:
        ``view`` (the JPEG; ``tile`` for a sheet's tile), ``view_json``, for a
        placement or deformable-fit picture ``labels`` and ``borders``."""
        listed = [
            (self.folder / PICTURE_FILE, self.view_kind),
            (self.folder / VIEW_FILE, "view_json"),
        ]
        if self.layers:
            listed += [
                (self.folder / LABELS_FILE, "labels"),
                (self.folder / BORDERS_FILE, "borders"),
            ]
        return listed


@dataclass(frozen=True)
class PictureRecord:
    """One indexed picture (a ``views.jsonl`` line, or a dry run's memory)."""

    seq: int
    name: str
    tool: str
    call: int
    path: str
    sections: tuple[str, ...] = ()
    mode: str | None = None
    layers: bool = False
    caption: str | None = None
    step: int | None = None
    recipe: dict[str, Any] | None = None
    registrations: dict[str, int] = field(default_factory=dict)
    picture: Picture | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_entry(cls, entry: dict[str, Any]) -> PictureRecord:
        step = entry.get("step")
        return cls(
            seq=int(entry["seq"]),
            name=str(entry.get("name", "")),
            tool=str(entry.get("tool", "")),
            call=int(entry.get("call", 0)),
            path=str(entry.get("path", "")),
            sections=tuple(entry.get("sections") or ()),
            mode=entry.get("mode"),
            layers=bool(entry.get("layers")),
            caption=entry.get("caption"),
            step=int(step) if step is not None else None,
            recipe=entry.get("recipe"),
            registrations={str(k): int(v) for k, v in (entry.get("registrations") or {}).items()},
        )


importlib.import_module("concurrent.futures.thread")


def _newest(records: Iterable[PictureRecord], exclude_tool: str | None) -> PictureRecord | None:
    found: PictureRecord | None = None
    for record in records:
        if record.tool != exclude_tool and (found is None or record.seq > found.seq):
            found = record
    return found


def artifacts(saved: Iterable[Saved], tool: str) -> tuple[list[dict[str, Any]], list[str]]:
    """``(artifacts, warnings)`` of a call's saved pictures, once the store
    is flushed: every file a picture's folder holds, ``{"path", "kind",
    "index"}`` (``index`` its place among the call's pictures, the number a
    reply's ``image_indexes`` give), the ``view`` with a ``label`` (the
    sections and mode it shows, else *tool*); a warning per picture whose
    JPEG is missing. What the doors that answer with file paths (the agent
    CLI, the library) report."""
    listed: list[dict[str, Any]] = []
    warnings: list[str] = []
    for picture in saved:
        label = ", ".join(picture.sections) + (f" ({picture.mode})" if picture.mode else "")
        for path, kind in picture.files():
            if path.exists():
                listed.append(
                    {
                        "path": str(path),
                        "kind": kind,
                        "index": picture.index,
                        **({"label": label or tool} if kind in ("view", "tile") else {}),
                    }
                )
            elif kind == "view":
                warnings.append(f"picture not saved: {path}")
    return listed, warnings


@contextlib.contextmanager
def captured() -> Iterator[list[Saved]]:
    """Collect every picture any store queues in this block (this thread or
    task), in order: what a door that answers with file paths (the CLI)
    reports. The files exist once the store is flushed."""
    found: list[Saved] = []
    token = _CAPTURES.set((*_CAPTURES.get(), found))
    try:
        yield found
    finally:
        _CAPTURES.reset(token)


def flush_all() -> None:
    """Wait until every store's queued pictures are written."""
    for store in list(_STORES):
        store.flush()


def at_exit(function: Callable[[], None]) -> None:
    """Run *function* when the interpreter exits, while threads still run.

    ``atexit`` is too late for work that starts threads: by then
    ``concurrent.futures`` takes no new work ("cannot schedule new futures
    after interpreter shutdown"), and the picture writer's TIFF encoder
    uses a thread pool. Python's threading exit hooks run
    before that one, last registered first; ``concurrent.futures.thread`` is
    imported above so that its hook is registered before any of ours. Falls
    back to ``atexit`` where the hook does not exist."""
    register = getattr(threading, "_register_atexit", None)
    if register is None:
        atexit.register(function)
        return
    try:
        register(function)
    except RuntimeError:
        atexit.register(function)


at_exit(flush_all)
atexit.register(flush_all)


def _items(seq: int, tool: str, pictures: Sequence[Picture], step: int | None) -> list[_Queued]:
    """The numbered pictures of one call, the first numbered *seq*."""
    return [
        _Queued(seq + index, view_name(seq + index, tool, picture.mode), index, picture, step)
        for index, picture in enumerate(pictures)
    ]


def view_name(seq: int, tool: str, mode: str | None) -> str:
    """``<seq>_<tool>[_<mode>]``: six-digit sequence, then what drew it."""
    parts = [f"{seq:06d}", _NAME_PART.sub("-", tool).strip("-") or "picture"]
    if mode:
        parts.append(_NAME_PART.sub("-", str(mode)).strip("-"))
    return "_".join(part for part in parts if part)


def view_number(name: str) -> int:
    """The sequence number of a picture named by :func:`view_name`."""
    return int(name.split("_", 1)[0])


@dataclass
class _Queued:
    seq: int
    name: str
    index: int
    picture: Picture
    step: int | None = None
    registrations: dict[str, int] | None = None


@dataclass
class _Call:
    tool: str
    call: int
    call_id: str | None
    arguments: Any
    pictures: list[_Queued]
    atlas: object


@dataclass
class Shown:
    """What one door call showed (:meth:`ViewStore.shown`): the pictures, in
    the order the model receives them, the call's arguments and its id."""

    pictures: list[Picture] = field(default_factory=list)
    arguments: Any = None
    call_id: str | None = None
    names: list[str] = field(default_factory=list)
    numbers: list[int] = field(default_factory=list)
    captions: list[str | None] = field(default_factory=list)

    def show(
        self, pictures: Iterable[Picture], *, arguments: Any = None, call_id: str | None = None
    ) -> None:
        """Record the pictures the door sends (and the call they answer)."""
        self.pictures.extend(pictures)
        self.arguments = arguments
        self.call_id = call_id


class ViewStore:
    """The job folder's saved pictures (see the module text)."""

    def __init__(self, layout: JobLayout) -> None:
        self.layout = layout
        self._lock = threading.Lock()
        self._queue: queue.Queue[_Call] = queue.Queue()
        self._running = False
        self._seq: int | None = None
        self._call = 0
        self.step_source: Callable[[], int] | None = None
        self.registration_source: Callable[[Sequence[str]], dict[str, int]] | None = None
        self._index_read = 0

    def _next_numbers(self) -> tuple[int, int]:
        """The next picture and call numbers, continuing the index's: a
        reopened job's, and another store's on the same folder (a running
        agent and a CLI call), read as the index grows."""
        if self._seq is None:
            self._seq, self._call, self._index_read = 1, 0, 0
        try:
            with self.layout.views_index.open("rb") as handle:
                handle.seek(self._index_read)
                for line in handle:
                    if not line.endswith(b"\n"):
                        break
                    self._index_read += len(line)
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    self._seq = max(self._seq, int(entry.get("seq", 0)) + 1)
                    self._call = max(self._call, int(entry.get("call", 0)))
        except OSError:
            pass
        return self._seq, self._call

    @contextlib.contextmanager
    def _numbering(self) -> Iterator[tuple[int, int]]:
        """The next picture and call numbers, reserved across processes.

        Numbers handed out are recorded in ``views.seq`` (the next picture
        and the last call) under its own file lock, before any picture is
        written, so two stores on one folder (two processes) that queue
        pictures before either writes never share a number. The block
        records the numbers it used (``self._seq`` / ``self._call``) on
        exit. Without a usable folder: the index alone, as before."""
        from filelock import FileLock, Timeout

        from langslice.runtime.files import write_json_atomic

        counter = self.layout.folder / VIEWS_COUNTER
        try:
            lock = FileLock(str(counter) + ".lock", timeout=NUMBERING_TIMEOUT_S)
            retried(lock.acquire)
        except (OSError, Timeout):
            yield self._next_numbers()
            return
        try:
            seq, call = self._next_numbers()
            try:
                held = json.loads(counter.read_text(encoding="utf-8"))
                seq = max(seq, int(held.get("seq", 0)))
                call = max(call, int(held.get("call", 0)))
            except (OSError, ValueError, TypeError, AttributeError):
                pass
            self._seq, self._call = seq, call
            yield seq, call
            write_json_atomic(str(counter), {"seq": self._seq, "call": self._call})
        finally:
            lock.release()

    def save(
        self,
        *,
        tool: str,
        pictures: Sequence[Picture],
        arguments: Any = None,
        call_id: str | None = None,
        atlas: Any = None,
        step: int | None = None,
        tiles: bool = False,
    ) -> list[str]:
        """Queue one call's pictures (in the order the model received them),
        each encoded as the doors encode it unless it holds the bytes a door
        sent. *atlas* draws placement pictures' layers. Returns the pictures'
        names at once; the files follow in the background. *step* is the
        history depth (default: ``step_source()``); *tiles*: the pictures are a
        sheet's tiles, shown in it rather than on their own (their JPEGs are
        artifacts of kind ``tile``)."""
        if not pictures:
            return []
        step = self._step(step)
        with self._lock, self._numbering() as (seq, call):
            call += 1
            items = _items(seq, tool, pictures, step)
            for item in items:
                item.registrations = self._registrations(item.picture)
            seq += len(items)
            for capture in _CAPTURES.get():
                capture.extend(
                    Saved(
                        self._folder(item.picture, item.name),
                        item.name,
                        item.picture.placed and atlas is not None,
                        sections=item.picture.sections,
                        mode=item.picture.mode,
                        index=item.index,
                        seq=item.seq,
                        view_kind="tile" if tiles else "view",
                    )
                    for item in items
                )
            self._seq, self._call = seq, call
            self._queue.put(_Call(tool, call, call_id, arguments, items, atlas))
            if not self._running:
                self._running = True
                _STORES.add(self)
                threading.Thread(target=self._work, name="langslice-views", daemon=True).start()
        return [item.name for item in items]

    def save_new(
        self,
        *,
        tool: str,
        pictures: list[Picture],
        arguments: Any = None,
        call_id: str | None = None,
        atlas: Any = None,
    ) -> list[str]:
        """Queue the pictures of one call that are not saved yet (:meth:`save`)
        and return every picture's name, in order: one already saved
        (``saved_as``) keeps its name and is not saved a second time."""
        fresh = [picture for picture in pictures if picture.saved_as is None]
        made = iter(
            self.save(tool=tool, pictures=fresh, arguments=arguments, call_id=call_id, atlas=atlas)
        )
        return [picture.saved_as or next(made) for picture in pictures]

    def _registrations(self, picture: Picture) -> dict[str, int] | None:
        """The registration each section of a picture is drawn under: its
        ``noted["registrations"]`` (a picture of a registration the section
        does not hold; empty for a proposal not written, which shows none),
        else the ones its sections hold now."""
        if not picture.sections:
            return None
        named = picture.noted.get("registrations")
        if isinstance(named, dict):
            return {str(key): int(value) for key, value in named.items()} or None
        if self.registration_source is None:
            return None
        try:
            found = self.registration_source(picture.sections)
        except Exception:
            logger.warning("Could not number the registrations of a picture", exc_info=True)
            return None
        return dict(found) or None

    def _step(self, step: int | None) -> int | None:
        if step is None and self.step_source is not None:
            with contextlib.suppress(Exception):
                return int(self.step_source())
        return step

    def records(self) -> list[PictureRecord]:
        """Every indexed picture, in order (queued pictures are written first)."""
        self.flush()
        found: list[PictureRecord] = []
        try:
            with self.layout.views_index.open("rb") as handle:
                for line in handle:
                    try:
                        found.append(PictureRecord.from_entry(json.loads(line)))
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            pass
        return found

    def lookup(self, seq: int) -> PictureRecord | None:
        """The picture numbered *seq*, or None."""
        for record in self.records():
            if record.seq == seq:
                return record
        return None

    def latest(self, exclude_tool: str | None = "zoom") -> PictureRecord | None:
        """The newest picture not drawn by *exclude_tool*, or None."""
        return _newest(self.records(), exclude_tool)

    @contextlib.contextmanager
    def shown(
        self,
        tool: str,
        *,
        atlas_of: Callable[[], Any] | None = None,
    ) -> Iterator[Shown]:
        """Save the pictures a door shows from this block, with their layers.

        The one hook every door uses (the agent tools and the MCP door through
        the tool pipeline; the CLI and scripts the
        same way): run the operation inside the block, then hand the pictures
        it shows to :meth:`Shown.show`. What each picture shows
        (:class:`~langslice.core.pictures.picture.Picture`) decides its folder, its
        mode and, for a placement picture, its layers (the atlas from
        *atlas_of*, asked only then). A block that raises saves nothing;
        saving never raises into the door.
        """
        call = Shown()
        yield call
        if not call.pictures:
            return
        placed = any(picture.placed for picture in call.pictures)
        try:
            call.names = self.save_new(
                tool=tool,
                pictures=call.pictures,
                arguments=call.arguments,
                call_id=call.call_id,
                atlas=atlas_of() if placed and atlas_of is not None else None,
            )
            call.numbers = [view_number(name) for name in call.names]
            call.captions = [picture.caption or None for picture in call.pictures]
        except Exception:
            logger.warning("Could not queue the pictures of %s", tool, exc_info=True)

    def flush(self) -> None:
        """Wait until every queued picture is written."""
        self._queue.join()

    def _work(self) -> None:
        """Write queued calls in order; end once the queue is empty."""
        while True:
            with self._lock:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    self._running = False
                    return
            try:
                self._write_call(item)
            except Exception:
                logger.warning("Could not save the pictures of a %s call", item.tool, exc_info=True)
            finally:
                self._queue.task_done()

    def _folder(self, picture: Picture, name: str) -> Path:
        sections = picture.sections
        if len(sections) == 1:
            return self.layout.section_views_dir(sections[0]) / name
        return self.layout.views_dir / name

    def _write_call(self, call: _Call) -> None:
        lines: list[str] = []
        for picture in call.pictures:
            try:
                lines.append(self._write_picture(call, picture))
            except Exception:
                logger.warning("Could not save picture %s", picture.name, exc_info=True)
        if lines:
            index = self.layout.views_index
            with index.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(lines))

    def _write_picture(self, call: _Call, item: _Queued) -> str:
        import tifffile

        picture = item.picture
        folder = self._folder(picture, item.name)
        folder.mkdir(parents=True, exist_ok=True)
        data = picture.jpeg if picture.jpeg is not None else encode_jpeg(picture.image)
        (folder / PICTURE_FILE).write_bytes(data)
        record: dict[str, Any] = {
            "format_version": VIEW_FORMAT_VERSION,
            "seq": item.seq,
            "name": item.name,
            "tool": call.tool,
            "call": call.call,
            "call_id": call.call_id,
            "index": item.index,
            "of": len(call.pictures),
            "arguments": call.arguments,
            "caption": picture.caption or None,
            "step": item.step,
            "recipe": picture.recipe,
            "registrations": item.registrations,
            "sections": list(picture.sections),
            "mode": picture.mode,
            "picture": {"file": PICTURE_FILE, "size": list(picture.image.size), "bytes": len(data)},
            "layers": {},
            "frame": None,
        }
        if picture.noted:
            record["extra"] = picture.noted
        if picture.placed and call.atlas is not None:
            labels, borders, frame = picture_layers(call.atlas, picture)
            tifffile.imwrite(folder / LABELS_FILE, labels, compression="zlib")
            Image.fromarray(np.ascontiguousarray(borders)).save(
                folder / BORDERS_FILE, format="PNG", optimize=True
            )
            record["layers"] = {"labels": LABELS_FILE, "borders": BORDERS_FILE}
            record["frame"] = frame
        text = json.dumps(record, indent=1, default=str) + "\n"
        (folder / VIEW_FILE).write_text(text, encoding="utf-8", newline="\n")
        entry = {
            "seq": item.seq,
            "name": item.name,
            "path": self.layout.relative(folder),
            "tool": call.tool,
            "call": call.call,
            "sections": record["sections"],
            "mode": record["mode"],
            "layers": bool(record["layers"]),
        }
        entry.update(
            {
                key: record[key]
                for key in ("caption", "step", "recipe", "registrations")
                if record[key] is not None
            }
        )
        return json.dumps(entry) + "\n"


class DiscardedViews(ViewStore):
    """A store that saves nothing to disk: a job that writes nothing
    (``Job.persist`` False: the CLI's dry run). It reads the pictures the job
    folder already holds (so a dry run resolves the picture numbers a real call
    would) and indexes the ones drawn in this process in memory, numbered after
    them, so :meth:`lookup` and :meth:`latest` work within the process; the
    newest :data:`KEPT_PICTURES` of those keep the picture itself
    (``PictureRecord.image``)."""

    KEPT_PICTURES = 24

    def __init__(self, layout: JobLayout) -> None:
        super().__init__(layout)
        self._memory: list[PictureRecord] = []

    def save(
        self,
        *,
        tool: str,
        pictures: Sequence[Picture],
        arguments: Any = None,
        call_id: str | None = None,
        atlas: Any = None,
        step: int | None = None,
        tiles: bool = False,
    ) -> list[str]:
        del tiles
        if not pictures:
            return []
        step = self._step(step)
        with self._lock:
            held = self._held() + self._memory
            call = max((r.call for r in held), default=0) + 1
            first = max((r.seq for r in held), default=0) + 1
            items = _items(first, tool, pictures, step)
            for item in items:
                shown = item.picture
                self._memory.append(
                    PictureRecord(
                        seq=item.seq,
                        name=item.name,
                        tool=tool,
                        call=call,
                        path="",
                        sections=shown.sections,
                        mode=shown.mode,
                        caption=shown.caption or None,
                        step=item.step,
                        recipe=shown.recipe,
                        picture=shown,
                    )
                )
            for at in range(max(0, len(self._memory) - self.KEPT_PICTURES)):
                old = self._memory[at]
                if old.picture is not None:
                    self._memory[at] = replace(old, picture=None)
        return [item.name for item in items]

    def _held(self) -> list[PictureRecord]:
        """The pictures the job folder holds already (read, never written)."""
        return super().records()

    def records(self) -> list[PictureRecord]:
        with self._lock:
            return self._held() + list(self._memory)
