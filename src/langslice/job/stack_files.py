"""The job's state on disk: ``stack.json`` and one ``section.json`` per section.

``stack.json`` holds what belongs to the whole stack (its image folder, atlas and cutting
plane, the settings as run, interval breaks, notes, whether it was submitted) and the ids
of its sections in discovered order; ``sections/<name>/section.json`` holds one section:
its order, orientation, position, cutting angles, affine, deformation, damage, landmarks,
layers and made images. Each file is replaced whole (a temporary file and a rename), so a
reader never sees half of one, and a save writes only the files whose content changed:
two processes that write different sections never overwrite each other, and of two that
write the same section the later save stands.

A job folder made before these files holds the whole state in ``state.json`` (format
10). It is read as it stands, and the job's first save writes the new files beside it;
``state.json`` is never deleted, and once ``stack.json`` exists it is never read again.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from langslice.core.jsonable import JsonObject, JsonValue
from langslice.core.stack.section import FLAT, SectionRecord
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import write_json_atomic

FORMAT_KEY = "format_version"
FORMAT_VERSION = 11
OLD_STATE_VERSION = 10
STACK_FILE = "stack.json"
SECTION_FILE = "section.json"
OLD_STATE_FILE = "state.json"
SECTIONS_KEY = "sections"
ANGLES_KEY = "cutting_angles_deg"
OPTIONAL_ROW_KEYS = ("layers", "images")

Stamp = tuple[int, int, int] | None


def file_stamp(path: str | os.PathLike[str]) -> Stamp:
    """A file's identity on disk (inode, size, modification time); None when unreadable."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_ino, info.st_size, info.st_mtime_ns)


def stack_to_json(state: Stack) -> dict[str, JsonValue]:
    """A whole stack in one JSON form: what a review snapshot holds.

    The cutting angles are written once, on the stack (``"cutting_angles_deg":
    {"pitch", "yaw"}``), when every section shares them; otherwise the stack's is null
    and each section row carries its own. A section row leaves out its empty ``layers``
    and ``images``.
    """
    data = state.to_json()
    rows = cast("list[dict[str, JsonValue]]", data["slices"])
    angles: JsonValue = None
    if not state.mixed_angles:
        angles = {"pitch": FLAT[0], "yaw": FLAT[1]}
        if rows:
            angles = rows[0][ANGLES_KEY]
        for row in rows:
            del row[ANGLES_KEY]
    for row in rows:
        for key in OPTIONAL_ROW_KEYS:
            if not row[key]:
                del row[key]
    data[ANGLES_KEY] = angles
    return data


def stack_from_json(data: Mapping[str, Any]) -> Stack:
    """The stack a :func:`stack_to_json` form holds (without a format version).

    A section row without its own angles carries the stack's. ``ValueError`` naming any
    unknown key, or a key of the wrong type.
    """
    shared = data.get(ANGLES_KEY)
    fields: dict[str, object] = {key: value for key, value in data.items() if key != ANGLES_KEY}
    rows = fields.get("slices")
    if isinstance(shared, Mapping) and isinstance(rows, list):
        fields["slices"] = [
            {**row, ANGLES_KEY: shared}
            if isinstance(row, Mapping) and not isinstance(row.get(ANGLES_KEY), Mapping)
            else row
            for row in cast("list[object]", rows)
        ]
    return Stack.from_json(fields)


def stack_file(layout: JobLayout) -> Path:
    """``<job folder>/stack.json``."""
    return layout.folder / STACK_FILE


def section_file(layout: JobLayout, section_id: str) -> Path:
    """``<job folder>/sections/<name>/section.json``."""
    return layout.section_dir(section_id) / SECTION_FILE


def old_state_file(layout: JobLayout) -> Path:
    """``<job folder>/state.json``, where a folder made before ``stack.json`` holds its state."""
    return layout.folder / OLD_STATE_FILE


def holds_state(folder: Path) -> bool:
    """Whether *folder* holds a job's state, in either form."""
    return (folder / STACK_FILE).is_file() or (folder / OLD_STATE_FILE).is_file()


def _versioned(path: Path, data: object, version: int) -> dict[str, Any]:
    """*data*, a file's JSON, without its format key; ``ValueError`` for another format."""
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a LangSlice job's state")
    held = cast("dict[str, Any]", data)
    found = held.get(FORMAT_KEY, 0)
    if not isinstance(found, int) or isinstance(found, bool) or found < 0:
        raise ValueError(f"{path}: unreadable format_version {found!r}")
    if found > version:
        raise ValueError(
            f"{path} was written by a newer LangSlice (format {found}; this version reads "
            f"format {version}). Update LangSlice to open it."
        )
    if found < version:
        raise ValueError(
            f"{path} was made by a LangSlice older than 0.3.0 (format {found}; this version "
            f"reads format {version}) and cannot be opened. Start a new job in another folder."
        )
    return {key: value for key, value in held.items() if key != FORMAT_KEY}


def _read_json(path: Path) -> object:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _stack_fields(state: Stack) -> dict[str, JsonValue]:
    """What ``stack.json`` holds of *state*: every field but the sections', and their ids."""
    data = state.to_json()
    del data["slices"]
    data[SECTIONS_KEY] = [section.id for section in state.slices]
    return data


def _section_fields(section: SectionRecord) -> dict[str, JsonValue]:
    """What a section's ``section.json`` holds: its row, without its empty ``layers`` and
    ``images``."""
    row = section.to_json()
    for key in OPTIONAL_ROW_KEYS:
        if not row[key]:
            del row[key]
    return row


class StackFiles:
    """Read and write one job folder's state files (see the module text).

    Remembers each file's content as last read or written, so :meth:`save` writes only what
    changed, and each file's stamp, so :meth:`refresh` rereads only what another process
    wrote since.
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
        if not top.is_file():
            return self._load_old()
        self._held, self._stamps = {}, {}
        stamp = file_stamp(top)
        fields = _versioned(top, _read_json(top), FORMAT_VERSION)
        ids = fields.pop(SECTIONS_KEY, None)
        if not isinstance(ids, list):
            raise ValueError(f"{top} lists no sections")
        rows = [self._read_section(str(sid)) for sid in cast("list[object]", ids)]
        try:
            state = Stack.from_json({**fields, "slices": []})
        except ValueError as exc:
            raise ValueError(f"{top}: {exc}") from exc
        state.slices = rows
        self._remember(top, _stack_fields(state), stamp)
        return state

    def _read_section(self, section_id: str) -> SectionRecord:
        path = section_file(self.layout, section_id)
        stamp = file_stamp(path)
        if stamp is None:
            raise ValueError(f"{path} is missing: the stack lists section {section_id}")
        try:
            record = SectionRecord.from_json(_versioned(path, _read_json(path), FORMAT_VERSION))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        self._remember(path, _section_fields(record), stamp)
        return record

    def _load_old(self) -> Stack | None:
        """The stack a folder made before ``stack.json`` holds in ``state.json``; nothing is
        remembered, so the first save writes every new file."""
        path = old_state_file(self.layout)
        if not path.is_file():
            return None
        self._held, self._stamps = {}, {}
        try:
            return stack_from_json(_versioned(path, _read_json(path), OLD_STATE_VERSION))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc

    def _remember(self, path: Path, held: JsonValue, stamp: Stamp) -> None:
        self._held[path] = held
        self._stamps[path] = stamp

    def refresh(self, state: Stack) -> bool:
        """Reread into *state* every file another process wrote since this one last read or
        wrote it; whether anything changed. A section reread is a new record object."""
        top = stack_file(self.layout)
        if top not in self._held:
            return False
        changed = False
        stamp = file_stamp(top)
        if stamp != self._stamps.get(top) and stamp is not None:
            fields = _versioned(top, _read_json(top), FORMAT_VERSION)
            fields.pop(SECTIONS_KEY, None)
            loaded = Stack.from_json({**fields, "slices": []})
            for name in type(state).model_fields:
                if name != "slices" and getattr(state, name) != getattr(loaded, name):
                    setattr(state, name, getattr(loaded, name))
                    changed = True
            self._remember(top, _stack_fields(state), stamp)
        for at, section in enumerate(state.slices):
            path = section_file(self.layout, section.id)
            stamp = file_stamp(path)
            if stamp is None or stamp == self._stamps.get(path):
                continue
            fresh = self._read_section(section.id)
            if fresh != section:
                state.slices[at] = fresh
                changed = True
        return changed

    def save(self, state: Stack) -> int:
        """Write every file whose content differs from what this job last read or wrote,
        the sections first and ``stack.json`` last; how many were written."""
        written = 0
        for section in state.slices:
            path = section_file(self.layout, section.id)
            written += self._write(path, _section_fields(section))
        written += self._write(stack_file(self.layout), _stack_fields(state))
        return written

    def _write(self, path: Path, held: dict[str, JsonValue]) -> int:
        if self._held.get(path) == held:
            return 0
        write_json_atomic(path, {FORMAT_KEY: FORMAT_VERSION, **held})
        self._remember(path, held, file_stamp(path))
        return 1


def stored_stack(folder: Path) -> Stack | None:
    """The stack the job folder *folder* holds, read now; None when it holds none.

    ``ValueError`` for a state of another format or one that does not load.
    """
    return StackFiles(JobLayout(folder)).load()


class StackReader:
    """A job folder's state as a viewer follows it: reread when any of its files changes.

    :attr:`value` is the whole stack in :func:`stack_to_json`'s form, or None while the
    folder holds no readable state.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._files = StackFiles(JobLayout(folder))
        self._stamps: tuple[Stamp, ...] | None = None
        self._ids: list[str] = []
        self.value: JsonObject | None = None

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
        value = None if state is None else cast("JsonObject", stack_to_json(state))
        if value == self.value:
            return False
        self.value = value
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
