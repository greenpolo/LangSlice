"""The job's state on disk: ``stack.json`` and one ``section.json`` per section.

``stack.json`` holds what belongs to the whole stack (its atlas and cutting plane, interval
breaks, notes, whether it was submitted) and the ids of its sections in discovered order;
``sections/<name>/section.json`` holds one section: its order, orientation, position, cutting
angles, affine, deformation, damage, landmarks, layers and made images. Each file is replaced
whole (a temporary file and a rename), so a reader never sees half of one, and a save writes
only the files whose content changed: two processes that write different sections never
overwrite each other, and of two that write the same section the later save stands.

A folder made by LangSlice 0.3 holds the whole state in ``state.json`` (format 10), and one
made since by files of format 11. Both are read through :mod:`langslice.core.stack.legacy`,
and the job's first save writes today's files (format 12); ``state.json`` is never deleted,
and once ``stack.json`` exists it is never read again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from langslice.core.jsonable import JsonValue
from langslice.core.stack import legacy
from langslice.core.stack.legacy import OLD_STACK_VERSION, OLD_STATE_VERSION
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import write_json_atomic

FORMAT_KEY = "format_version"
FORMAT_VERSION = 12
STACK_FILE = "stack.json"
SECTION_FILE = "section.json"
OLD_STATE_FILE = "state.json"
SECTIONS_KEY = "sections"

Stamp = tuple[int, int, int] | None

__all__ = ["OLD_STACK_VERSION", "OLD_STATE_VERSION"]


def file_stamp(path: str | os.PathLike[str]) -> Stamp:
    """A file's identity on disk (inode, size, modification time); None when unreadable."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_ino, info.st_size, info.st_mtime_ns)


def stack_file(layout: JobLayout) -> Path:
    """``<job folder>/stack.json``."""
    return layout.folder / STACK_FILE


def section_file(layout: JobLayout, section_id: str) -> Path:
    """``<job folder>/sections/<name>/section.json``."""
    return layout.section_dir(section_id) / SECTION_FILE


def old_state_file(layout: JobLayout) -> Path:
    """``<job folder>/state.json``, where a folder made by 0.3 holds its state."""
    return layout.folder / OLD_STATE_FILE


def holds_state(folder: Path) -> bool:
    """Whether *folder* holds a job's state, in either form."""
    return (folder / STACK_FILE).is_file() or (folder / OLD_STATE_FILE).is_file()


def versioned(path: Path, readable: tuple[int, ...]) -> tuple[int, dict[str, Any]]:
    """``(format, fields)`` of the JSON file *path*; ``ValueError`` for a format none of
    *readable* names, saying what to do."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a LangSlice job's state")
    held: dict[str, Any] = dict(data)
    found = held.pop(FORMAT_KEY, 0)
    if not isinstance(found, int) or isinstance(found, bool) or found < 0:
        raise ValueError(f"{path}: unreadable format_version {found!r}")
    if found > max(readable):
        raise ValueError(
            f"{path} was written by a newer LangSlice (format {found}; this version reads "
            f"format {max(readable)}). Update LangSlice to open it."
        )
    if found not in readable:
        raise ValueError(
            f"{path} was made by a LangSlice older than 0.3.0 (format {found}; this version "
            f"reads format {min(readable)} and later) and cannot be opened. Start a new job in "
            "another folder."
        )
    return found, held


def _stack_fields(state: Stack) -> dict[str, JsonValue]:
    """What ``stack.json`` holds of *state*: every field but the sections', and their ids."""
    data = state.to_json()
    del data["slices"]
    data[SECTIONS_KEY] = [section.id for section in state.slices]
    return data


def snapshot_json(state: Stack) -> dict[str, JsonValue]:
    """A whole stack in one file's JSON (a review snapshot), with its format."""
    return {FORMAT_KEY: FORMAT_VERSION, **state.to_json()}


def snapshot_stack(path: Path, job_folder: Path) -> Stack:
    """The stack a :func:`snapshot_json` file holds, or one saved before snapshots had a
    format; ``ValueError`` for one that does not load."""
    version, fields = versioned(path, (0, FORMAT_VERSION))
    if version == FORMAT_VERSION:
        return Stack.from_json(fields)
    return Stack.from_json(legacy.whole_stack(fields, job_folder))


class StackFiles:
    """Read and write one job folder's state files (see the module text).

    Remembers each file's content as last read or written, so :meth:`save` writes only what
    changed, and each file's stamp, so :meth:`refreshed` rereads only what another process
    wrote since. A file of an older format is remembered as unwritten, so the first save
    writes it in today's.
    """

    def __init__(self, layout: JobLayout) -> None:
        self.layout = layout
        self._held: dict[Path, JsonValue] = {}
        self._stamps: dict[Path, Stamp] = {}

    def load(self) -> Stack | None:
        """The stack the folder holds, read now; None when it holds none.

        ``ValueError`` naming the file for a state of another format, a missing section
        file or one that does not load.
        """
        top = stack_file(self.layout)
        self._held, self._stamps = {}, {}
        if not top.is_file():
            return self._load_old()
        stamp = file_stamp(top)
        version, state, ids = self._read_top(top)
        state.slices = [self._read_section(sid) for sid in ids]
        self._held[top] = _stack_fields(state) if version == FORMAT_VERSION else None
        self._stamps[top] = stamp
        return state

    def _read_top(self, top: Path) -> tuple[int, Stack, list[str]]:
        """``(format, the stack without its sections, their ids)`` of ``stack.json``."""
        version, fields = versioned(top, (OLD_STACK_VERSION, FORMAT_VERSION))
        if version == OLD_STACK_VERSION:
            fields = legacy.stack_fields(fields)
        ids = fields.pop(SECTIONS_KEY, None)
        if not isinstance(ids, list):
            raise ValueError(f"{top} lists no sections")
        try:
            state = Stack.from_json({**fields, "slices": []})
        except ValueError as exc:
            raise ValueError(f"{top}: {exc}") from exc
        return version, state, [str(sid) for sid in ids]

    def _read_section(self, section_id: str) -> SectionRecord:
        path = section_file(self.layout, section_id)
        stamp = file_stamp(path)
        if stamp is None:
            raise ValueError(f"{path} is missing: the stack lists section {section_id}")
        try:
            version, fields = versioned(path, (OLD_STACK_VERSION, FORMAT_VERSION))
            if version == OLD_STACK_VERSION:
                fields = legacy.section_row(fields, self.layout.folder)
            record = SectionRecord.from_json(fields)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        self._held[path] = record.to_json() if version == FORMAT_VERSION else None
        self._stamps[path] = stamp
        return record

    def _load_old(self) -> Stack | None:
        """The stack a folder made by 0.3 holds in ``state.json``; nothing is remembered, so
        the first save writes every new file."""
        path = old_state_file(self.layout)
        if not path.is_file():
            return None
        try:
            _version, fields = versioned(path, (OLD_STATE_VERSION,))
            return Stack.from_json(legacy.whole_stack(fields, self.layout.folder))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc

    def refreshed(self, state: Stack) -> Stack | None:
        """*state* with every file another process wrote since this one last read or wrote it
        read again, as a new stack (its unchanged sections shared); None when nothing
        changed."""
        top = stack_file(self.layout)
        if top not in self._stamps:
            return None
        changed = False
        fresh = state.model_copy(update={"slices": list(state.slices)})
        stamp = file_stamp(top)
        if stamp != self._stamps.get(top) and stamp is not None:
            version, loaded, _ids = self._read_top(top)
            for name in type(state).model_fields:
                if name != "slices" and getattr(fresh, name) != getattr(loaded, name):
                    setattr(fresh, name, getattr(loaded, name))
                    changed = True
            self._held[top] = _stack_fields(fresh) if version == FORMAT_VERSION else None
            self._stamps[top] = stamp
        for at, section in enumerate(state.slices):
            path = section_file(self.layout, section.id)
            stamp = file_stamp(path)
            if stamp is None or stamp == self._stamps.get(path):
                continue
            record = self._read_section(section.id)
            if record != section:
                fresh.slices[at] = record
                changed = True
        return fresh if changed else None

    def save(self, state: Stack) -> int:
        """Write every file whose content differs from what this job last read or wrote,
        the sections first and ``stack.json`` last; how many were written."""
        written = 0
        for section in state.slices:
            written += self._write(section_file(self.layout, section.id), section.to_json())
        written += self._write(stack_file(self.layout), _stack_fields(state))
        return written

    def _write(self, path: Path, held: dict[str, JsonValue]) -> int:
        if self._held.get(path) == held:
            return 0
        write_json_atomic(path, {FORMAT_KEY: FORMAT_VERSION, **held})
        self._held[path] = held
        self._stamps[path] = file_stamp(path)
        return 1


def stored_stack(folder: Path) -> Stack | None:
    """The stack the job folder *folder* holds, read now; None when it holds none.

    ``ValueError`` for a state of another format or one that does not load.
    """
    return StackFiles(JobLayout(folder)).load()


class StackReader:
    """A job folder's state as a viewer follows it: reread when any of its files changes.

    :attr:`value` is the stack, or None while the folder holds no readable state.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._files = StackFiles(JobLayout(folder))
        self._stamps: tuple[Stamp, ...] | None = None
        self._ids: list[str] = []
        self.value: Stack | None = None

    def _stamp(self) -> tuple[Stamp, ...]:
        layout = self._files.layout
        top = stack_file(layout)
        if not top.is_file():
            return (file_stamp(old_state_file(layout)),)
        return (file_stamp(top), *(file_stamp(section_file(layout, sid)) for sid in self._ids))

    def read(self) -> bool:
        """Reread when a file changed; whether the value changed."""
        stamps = self._stamp()
        if stamps == self._stamps:
            return False
        try:
            state = self._files.load()
        except (OSError, ValueError):
            return False
        self._ids = [] if state is None else [section.id for section in state.slices]
        self._stamps = self._stamp()
        if state == self.value:
            return False
        self.value = state
        return True

    def changed_at(self) -> float:
        """When the newest of the state's files was written (seconds since the epoch), 0 if
        none is."""
        layout = self._files.layout
        paths = [stack_file(layout), old_state_file(layout)]
        paths += [section_file(layout, sid) for sid in self._ids]
        latest = 0.0
        for path in paths:
            try:
                latest = max(latest, path.stat().st_mtime)
            except OSError:
                continue
        return latest
