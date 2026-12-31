"""Every picture the model was shown, saved in the job folder.

Per picture, one folder ``<seq>_<tool>[_<mode>]`` (``seq`` zero-padded, one number per picture
across the job's life): under ``sections/<name>/views/`` for a picture of one section, else under
``views/``, holding ``view.jpg`` and ``view.json``; ``views.jsonl`` indexes them in order. A save
is written before it returns, numbered under ``views.seq``'s lock, which every process that
saves in the folder takes.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from filelock import FileLock
from pydantic import BaseModel, ConfigDict, ValidationError

from langslice.core.pictures.jpeg import encode_jpeg
from langslice.core.pictures.picture import Picture
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import retried, write_json_atomic

VIEWS_COUNTER = "views.seq"
NUMBERING_TIMEOUT_S = 30.0
VIEW_FORMAT_VERSION = 1
PICTURE_FILE = "view.jpg"
VIEW_FILE = "view.json"

_NAME_PART = re.compile(r"[^a-zA-Z0-9_]+")


class PictureRecord(BaseModel):
    """One saved picture, as its ``views.jsonl`` line holds it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    seq: int
    name: str = ""
    path: str = ""
    tool: str = ""
    call: int = 0
    sections: tuple[str, ...] = ()
    mode: str | None = None
    caption: str | None = None
    recipe: dict[str, Any] | None = None


class _Counter(BaseModel):
    """``views.seq``: the next picture number and the last call number handed out."""

    model_config = ConfigDict(extra="ignore")

    seq: int = 1
    call: int = 0


@dataclass(frozen=True)
class _Call:
    """One save: the tool, its call number and id, its arguments and how many pictures."""

    tool: str
    number: int
    call_id: str | None
    arguments: object
    pictures: int


def view_name(seq: int, tool: str, mode: str | None) -> str:
    """``<seq>_<tool>[_<mode>]``: six-digit sequence, then what drew it."""
    parts = [f"{seq:06d}", _NAME_PART.sub("-", tool).strip("-") or "picture"]
    if mode:
        parts.append(_NAME_PART.sub("-", str(mode)).strip("-"))
    return "_".join(part for part in parts if part)


def view_number(name: str) -> int:
    """The sequence number of a picture named by :func:`view_name`."""
    return int(name.split("_", 1)[0])


class ViewStore:
    """The job folder's saved pictures, read back by number. *persist* False numbers the
    pictures it is given and writes nothing."""

    def __init__(self, layout: JobLayout, *, persist: bool = True) -> None:
        self.layout = layout
        self.persist = persist
        self._lock = threading.Lock()
        self._records: list[PictureRecord] = []
        self._read_bytes = 0
        self._unsaved = _Counter()

    def write(
        self,
        *,
        tool: str,
        pictures: Sequence[Picture],
        arguments: object = None,
        call_id: str | None = None,
    ) -> list[Picture]:
        """Save one call's pictures, in the order the model received them, and return each
        numbered, its ``path`` the saved ``view.jpg`` (None when the store writes nothing)."""
        if not pictures:
            return []
        with self._lock, self._numbers() as numbers:
            numbers.call += 1
            first, numbers.seq = numbers.seq, numbers.seq + len(pictures)
            if not self.persist:
                return [
                    replace(picture, number=first + index, path=None)
                    for index, picture in enumerate(pictures)
                ]
            call = _Call(tool, numbers.call, call_id, arguments, len(pictures))
            written = [
                self._written(picture, first + index, index, call)
                for index, picture in enumerate(pictures)
            ]
            with self.layout.views_index.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(line for _picture, line in written))
        return [picture for picture, _line in written]

    def save(
        self,
        *,
        tool: str,
        pictures: Sequence[Picture],
        arguments: object = None,
        call_id: str | None = None,
        atlas: object = None,
        tiles: bool = False,
    ) -> list[str]:
        """The names of :meth:`write`'s pictures (*atlas* and *tiles* are not used)."""
        del atlas, tiles
        saved = self.write(tool=tool, pictures=pictures, arguments=arguments, call_id=call_id)
        return [view_name(picture.number or 0, tool, picture.mode) for picture in saved]

    def records(self) -> list[PictureRecord]:
        """Every indexed picture, in order."""
        with self._lock:
            self._take_in()
            return list(self._records)

    def lookup(self, seq: int) -> PictureRecord | None:
        """The first picture numbered *seq*, or None."""
        return next((record for record in self.records() if record.seq == seq), None)

    def latest(self, exclude_tool: str | None = None) -> PictureRecord | None:
        """The picture with the highest number not drawn by *exclude_tool*, or None."""
        found: PictureRecord | None = None
        for record in self.records():
            if record.tool != exclude_tool and (found is None or record.seq > found.seq):
                found = record
        return found

    def _take_in(self) -> None:
        """Read the whole lines the index gained since the last read (from its start when it
        shrank)."""
        try:
            with self.layout.views_index.open("rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                if size < self._read_bytes:
                    self._records, self._read_bytes = [], 0
                handle.seek(self._read_bytes)
                grown = handle.read(size - self._read_bytes)
        except FileNotFoundError:
            self._records, self._read_bytes = [], 0
            return
        ended = grown.rfind(b"\n") + 1
        for line in grown[:ended].splitlines():
            try:
                self._records.append(PictureRecord.model_validate_json(line))
            except ValidationError:
                continue
        self._read_bytes += ended

    @contextmanager
    def _numbers(self) -> Iterator[_Counter]:
        """The next numbers, held across processes; saved as the block ends."""
        if not self.persist:
            self._take_in()
            self._unsaved.seq = max([self._unsaved.seq, *(r.seq + 1 for r in self._records)])
            yield self._unsaved
            return
        counter = self.layout.folder / VIEWS_COUNTER
        lock = FileLock(str(counter) + ".lock", timeout=NUMBERING_TIMEOUT_S)
        retried(lock.acquire)
        try:
            try:
                held = _Counter.model_validate_json(counter.read_bytes())
            except (FileNotFoundError, ValidationError):
                held = _Counter()
            self._take_in()
            held.seq = max([held.seq, *(record.seq + 1 for record in self._records)])
            held.call = max([held.call, *(record.call for record in self._records)])
            yield held
            write_json_atomic(str(counter), held.model_dump())
        finally:
            lock.release()

    def _written(self, picture: Picture, seq: int, index: int, call: _Call) -> tuple[Picture, str]:
        """Write *picture*'s folder, the *index*-th of *call*'s; the picture as saved and its
        index line."""
        name = view_name(seq, call.tool, picture.mode)
        sections = picture.sections
        root = (
            self.layout.section_views_dir(sections[0])
            if len(sections) == 1
            else self.layout.views_dir
        )
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        data = encode_jpeg(picture.image)
        (folder / PICTURE_FILE).write_bytes(data)
        caption = picture.caption or None
        view: dict[str, Any] = {
            "format_version": VIEW_FORMAT_VERSION,
            "seq": seq,
            "name": name,
            "tool": call.tool,
            "call": call.number,
            "call_id": call.call_id,
            "index": index,
            "of": call.pictures,
            "arguments": call.arguments,
            "caption": caption,
            "recipe": picture.recipe,
            "sections": list(sections),
            "mode": picture.mode,
            "picture": {"file": PICTURE_FILE, "size": list(picture.image.size), "bytes": len(data)},
            **({"extra": picture.noted} if picture.noted else {}),
        }
        text = json.dumps(view, indent=1, default=str) + "\n"
        (folder / VIEW_FILE).write_text(text, encoding="utf-8", newline="\n")
        line: dict[str, Any] = {
            "seq": seq,
            "name": name,
            "path": self.layout.relative(folder),
            "tool": call.tool,
            "call": call.number,
            "sections": list(sections),
            "mode": picture.mode,
            **({"caption": caption} if caption is not None else {}),
            **({"recipe": picture.recipe} if picture.recipe is not None else {}),
        }
        saved = replace(picture, number=seq, path=folder / PICTURE_FILE)
        return saved, json.dumps(line, default=str) + "\n"
