"""Every picture the model was shown, saved in the job folder with its layers.

Per picture, one folder ``<seq>_<tool>[_<mode>]`` (``seq`` zero-padded, one
number per picture across the job's life): under ``sections/<name>/views/`` for a picture
of one section, else under ``views/``; ``views.jsonl`` indexes them in order.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import importlib
import json
import logging
import os
import queue
import re
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image

from langslice.core.pictures.jpeg import encode_jpeg
from langslice.core.pictures.layers import picture_layers
from langslice.core.pictures.picture import VIEW_FILE, Picture
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import retried
from langslice.runtime.machine import io_threads

VIEWS_COUNTER = "views.seq"
NUMBERING_TIMEOUT_S = 30.0
INDEX_GUARD_BYTES = 64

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
        """``(path, kind)`` of every file the picture's folder will hold."""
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


def _indexed(line: bytes) -> PictureRecord | None:
    """The picture one line of the index holds; None for a line that holds none."""
    try:
        return PictureRecord.from_entry(json.loads(line))
    except (ValueError, KeyError, TypeError):
        return None


@dataclass(frozen=True)
class _Line:
    """One picture's line of the index: its number, its tool and the bytes it lies in."""

    seq: int
    tool: str
    start: int
    size: int


class _Index:
    """``views.jsonl`` by picture number, read as it grows.

    The index only gains lines, so each is parsed once: finding a picture reads the lines added
    since the last time, then the one line it wants. Reading every line for every picture a call
    returned cost a call more the more pictures the job already had. The last
    :data:`INDEX_GUARD_BYTES` before the place read to are checked each time: a file that shrank,
    or holds other bytes there, is read again from its start.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._lines: list[_Line] = []
        self._first: dict[int, _Line] = {}
        self._read = 0
        self._guard = b""

    def numbered(self, seq: int) -> PictureRecord | None:
        """The first picture numbered *seq*, or None."""
        return self._found(lambda: self._first.get(seq), lambda last: last.seq == seq)

    def newest(self, exclude_tool: str | None) -> PictureRecord | None:
        """The picture with the highest number not drawn by *exclude_tool*, or None."""

        def highest() -> _Line | None:
            found: _Line | None = None
            for line in self._lines:
                if line.tool != exclude_tool and (found is None or line.seq > found.seq):
                    found = line
            return found

        return self._found(highest, lambda last: last.tool != exclude_tool, newest=True)

    def _found(
        self,
        pick: Callable[[], _Line | None],
        takes: Callable[[PictureRecord], bool],
        *,
        newest: bool = False,
    ) -> PictureRecord | None:
        """The picture of the line *pick* chooses once the file's new lines are taken in, read
        from the file again. A last line not ended yet counts when it *takes* it and no line was
        chosen, or, for the *newest*, when its number is the higher."""
        with self._lock:
            for _ in range(2):
                try:
                    with self.path.open("rb") as handle:
                        last = self._grown(handle)
                        line = pick()
                        held = None if line is None else self._held(handle, line)
                except OSError:
                    return None
                if line is not None and held is None:
                    self._forget()
                    continue
                if last is None or not takes(last):
                    return held
                if held is None or (newest and last.seq > held.seq):
                    return last
                return held
        return None

    def _forget(self) -> None:
        self._lines, self._first, self._read, self._guard = [], {}, 0, b""

    def _grown(self, handle: BinaryIO) -> PictureRecord | None:
        """Take in the complete lines the file gained; the picture of a last line not ended."""
        size = handle.seek(0, os.SEEK_END)
        handle.seek(max(0, self._read - len(self._guard)))
        if size < self._read or handle.read(len(self._guard)) != self._guard:
            self._forget()
            handle.seek(0)
        *lines, rest = handle.read(size - self._read).split(b"\n")
        for body in lines:
            raw = body + b"\n"
            record = _indexed(raw)
            if record is not None:
                line = _Line(record.seq, record.tool, self._read, len(raw))
                self._lines.append(line)
                self._first.setdefault(line.seq, line)
            self._read += len(raw)
            self._guard = (self._guard + raw)[-INDEX_GUARD_BYTES:]
        return _indexed(rest) if rest else None

    def _held(self, handle: BinaryIO, line: _Line) -> PictureRecord | None:
        """The picture *line* names as the file holds it now; None when it no longer does."""
        handle.seek(line.start)
        record = _indexed(handle.read(line.size))
        if record is None or (record.seq, record.tool) != (line.seq, line.tool):
            return None
        return record


def artifacts(saved: Iterable[Saved], tool: str) -> tuple[list[dict[str, Any]], list[str]]:
    """``(artifacts, warnings)`` of a call's saved pictures once flushed."""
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
    """Collect every picture any store queues in this block, in order."""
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

    ``atexit`` is too late for work that starts threads: by then ``concurrent.futures``
    takes no new work. Falls back to ``atexit`` where the threading exit hook does not
    exist.
    """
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
    """What one door call showed (:meth:`ViewStore.shown`): its pictures, arguments and id."""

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
    """The job folder's saved pictures: written on a background thread, read back by number."""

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
        self._index = _Index(layout.views_index)

    def _next_numbers(self) -> tuple[int, int]:
        """The next picture and call numbers, continuing the index's, read as it grows."""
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
        """The next picture and call numbers, reserved across processes."""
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
        """Queue one call's pictures (in the order the model received them), each encoded as
        the doors encode it unless it holds the bytes a door sent. Returns the pictures'
        names at once; the files follow in the background. *atlas* draws placement pictures'
        layers; *step* is the history depth (default: ``step_source()``); *tiles*: the
        pictures are a sheet's tiles (their JPEGs are artifacts of kind ``tile``).
        """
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
        """Queue the call's pictures not saved yet; every picture's name, in order."""
        fresh = [picture for picture in pictures if picture.saved_as is None]
        made = iter(
            self.save(tool=tool, pictures=fresh, arguments=arguments, call_id=call_id, atlas=atlas)
        )
        return [picture.saved_as or next(made) for picture in pictures]

    def _registrations(self, picture: Picture) -> dict[str, int] | None:
        """The registration each section of a picture is drawn under."""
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
                    record = _indexed(line)
                    if record is not None:
                        found.append(record)
        except OSError:
            pass
        return found

    def lookup(self, seq: int) -> PictureRecord | None:
        """The picture numbered *seq*, or None (queued pictures are written first)."""
        self.flush()
        return self._index.numbered(seq)

    def latest(self, exclude_tool: str | None = "zoom") -> PictureRecord | None:
        """The newest picture not drawn by *exclude_tool*, or None."""
        self.flush()
        return self._index.newest(exclude_tool)

    @contextlib.contextmanager
    def shown(
        self,
        tool: str,
        *,
        atlas_of: Callable[[], Any] | None = None,
    ) -> Iterator[Shown]:
        """Save the pictures a door shows from this block, with their layers.

        The one hook every door uses: run the operation inside the block, then hand the
        pictures it shows to :meth:`Shown.show`. What each picture shows decides its folder,
        its mode and, for a placement picture, its layers (the atlas from *atlas_of*). A
        block that raises saves nothing; saving never raises into the door.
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
        """Write the files of *call*'s pictures, at once on as many threads as the machine opens
        images on, then their index lines in the call's order. A picture's files are its own, so
        they are the files written in turn; in turn they are written when no thread takes work
        (the interpreter is exiting)."""

        def written(item: _Queued) -> str | None:
            try:
                return self._write_picture(call, item)
            except Exception:
                logger.warning("Could not save picture %s", item.name, exc_info=True)
                return None

        at_once = min(len(call.pictures), io_threads())
        saved: list[str | None] | None = None
        if at_once > 1:
            try:
                with ThreadPoolExecutor(at_once, thread_name_prefix="langslice-views") as pool:
                    saved = list(pool.map(written, call.pictures))
            except RuntimeError:
                saved = None
        if saved is None:
            saved = [written(item) for item in call.pictures]
        lines = [line for line in saved if line is not None]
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
    """A store that saves nothing to disk (``Job.persist`` False: the CLI's dry run).

    It reads the pictures the job folder already holds and indexes the ones drawn in
    this process in memory, numbered after them; the newest :data:`KEPT_PICTURES` keep
    the picture itself (``PictureRecord.image``).
    """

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

    def lookup(self, seq: int) -> PictureRecord | None:
        return next((record for record in self.records() if record.seq == seq), None)

    def latest(self, exclude_tool: str | None = "zoom") -> PictureRecord | None:
        return _newest(self.records(), exclude_tool)
