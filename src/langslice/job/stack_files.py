"""The job's state on disk: ``stack.json`` (the stack's fields and its section ids) and one
``sections/<name>/section.json`` per section, each replaced whole; a save writes only the files
that changed, so processes writing different sections never overwrite each other. Older
folders (0.3's ``state.json``, format 11) are read through :mod:`langslice.core.stack.legacy`.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path

from langslice.core.jsonable import JsonValue
from langslice.core.stack import legacy
from langslice.core.stack.legacy import OLD_STACK_VERSION, OLD_STATE_VERSION
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import FORMAT_KEY, JobLayout, versioned
from langslice.runtime.files import write_json_atomic

logger = logging.getLogger(__name__)

FORMAT_VERSION = 12
STACK_FILE = "stack.json"
SECTION_FILE = "section.json"
OLD_STATE_FILE = "state.json"
SNAPSHOT = "snapshot"
"""A review snapshot is ``scratch/review/snapshot-<time>.json``."""

Stamp = tuple[int, int, int] | None
Held = dict[str, tuple[str, ...]]

__all__ = ["FORMAT_KEY", "OLD_STACK_VERSION", "OLD_STATE_VERSION"]


def file_stamp(path: Path) -> Stamp:
    """A file's identity on disk (inode, size, modification time); None when unreadable."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_ino, info.st_size, info.st_mtime_ns)


def holds_state(folder: Path) -> bool:
    """Whether *folder* holds a job's state, in either form."""
    return (folder / STACK_FILE).is_file() or (folder / OLD_STATE_FILE).is_file()


def review_dir(layout: JobLayout) -> Path:
    """Where the fresh-eyes review keeps its snapshots, ``scratch/review/``."""
    return layout.scratch_dir / "review"


def _stack_fields(state: Stack) -> dict[str, JsonValue]:
    """``stack.json``'s content: every field but the sections, and their ids."""
    data = state.to_json()
    del data["slices"]
    return {**data, "sections": [section.id for section in state.slices]}


def snapshot_json(state: Stack) -> dict[str, JsonValue]:
    """A whole stack in one file's JSON (a review snapshot), with its format."""
    return {FORMAT_KEY: FORMAT_VERSION, **state.to_json()}


def snapshot_stack(path: Path, job_folder: Path) -> Stack:
    """The stack a :func:`snapshot_json` file holds (or one saved before snapshots had a
    format); ``ValueError`` for one that does not load."""
    version, fields = versioned(path, (0, FORMAT_VERSION))
    return Stack.from_json(fields if version else legacy.whole_stack(fields, job_folder))


class StackFiles:
    """One job folder's state files: remembers each file's content and stamp as last read or
    written, so :meth:`save` writes only what changed and :meth:`refreshed` rereads only when
    another process wrote. A file of an older format is remembered unwritten. *anchor* converts
    six-number transforms in each stack read (:func:`~langslice.core.stack.legacy.anchored`)."""

    def __init__(self, layout: JobLayout, anchor: Callable[[Stack], None] | None = None) -> None:
        self.layout = layout
        self.anchor = anchor
        self._held: dict[Path, JsonValue] = {}
        self.stamps: dict[Path, Stamp] = {}

    def load(self) -> Stack | None:
        """The stack the folder holds, read now; None when it holds none. ``ValueError`` naming
        the file for another format, a missing section file or one that does not load."""
        top, old = self.layout.folder / STACK_FILE, self.layout.folder / OLD_STATE_FILE
        held: dict[Path, JsonValue] = {}
        stamps = {top: file_stamp(top), old: file_stamp(old)}
        state = None
        if stamps[top] is not None:
            state = self._read(top, held, stamps)
        elif stamps[old] is not None:
            try:
                _version, fields = versioned(old, (OLD_STATE_VERSION,))
                state = Stack.from_json(legacy.whole_stack(fields, self.layout.folder))
            except ValueError as exc:
                raise ValueError(f"{old}: {exc}") from exc
        self._held, self.stamps = held, stamps
        if state is not None and self.anchor is not None:
            self.anchor(state)
        return state

    def _read(self, top: Path, held: dict[Path, JsonValue], stamps: dict[Path, Stamp]) -> Stack:
        current = (OLD_STACK_VERSION, FORMAT_VERSION)
        try:
            version, fields = versioned(top, current)
            ids = [str(sid) for sid in fields.pop("sections")]
            extra = "forbid" if version == FORMAT_VERSION else "ignore"
            state = Stack.model_validate({**fields, "slices": []}, extra=extra)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{top}: {exc}") from exc
        for sid in ids:
            path = self.layout.section_dir(sid) / SECTION_FILE
            stamps[path] = file_stamp(path)
            if stamps[path] is None:
                raise ValueError(f"{path} is missing: the stack lists section {sid}")
            try:
                version_here, row = versioned(path, current)
                if version_here == FORMAT_VERSION:
                    record = SectionRecord.from_json(row)
                    held[path] = record.to_json()
                else:
                    record = legacy.old_section(row, self.layout.folder)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            state.slices.append(record)
        if version == FORMAT_VERSION:
            held[top] = _stack_fields(state)
        return state

    def changed(self) -> bool:
        """Whether a file changed since this job last read or wrote it (True before a read)."""
        return not self.stamps or any(file_stamp(p) != s for p, s in self.stamps.items())

    def refreshed(self, state: Stack) -> Stack | None:
        """The folder's stack read again when another process wrote since; None when nothing
        changed."""
        if not self.stamps or not self.changed():
            return None
        fresh = self.load()
        return None if fresh is None or fresh == state else fresh

    def save(self, state: Stack) -> int:
        """Write every file whose content differs from what was last read or written, the
        sections first and ``stack.json`` last; how many were written."""
        files = [(self.layout.section_dir(s.id) / SECTION_FILE, s.to_json()) for s in state.slices]
        files.append((self.layout.folder / STACK_FILE, _stack_fields(state)))
        written = 0
        for path, held in files:
            if self._held.get(path) != held:
                write_json_atomic(path, {FORMAT_KEY: FORMAT_VERSION, **held})
                self._held[path], self.stamps[path] = held, file_stamp(path)
                written += 1
        return written


def stored_stack(folder: Path) -> Stack | None:
    """The stack the job folder *folder* holds, read now; None when it holds none."""
    return StackFiles(JobLayout(folder)).load()


class StackReader:
    """A job folder's state as a viewer follows it: :attr:`value` is the stack (None while the
    folder holds no readable state), reread when any of its files changes."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._files = StackFiles(JobLayout(folder))
        self.value: Stack | None = None

    def read(self) -> bool:
        """Reread when a file changed; whether the value changed."""
        if not self._files.changed():
            return False
        try:
            state = self._files.load()
        except (OSError, ValueError):
            return False
        changed, self.value = state != self.value, state
        return changed

    def changed_at(self) -> float:
        """When the newest state file was written (seconds since the epoch), 0 if none is."""
        stamps = [file_stamp(path) for path in self._files.stamps]
        return max((stamp[2] / 1e9 for stamp in stamps if stamp is not None), default=0.0)


def held_records(state: Stack) -> Held:
    """The record folders each section's deformation names, by section."""
    return {s.id: s.deformation.records for s in state.slices if s.deformation is not None}


def delete_replaced(layout: JobLayout, before: Held, after: Held) -> None:
    """Delete the record folders *before* named for a section whose deformation *after*
    replaced, but those *after* or a review snapshot (``put-back`` reads them) names for it."""
    replaced = {section: names for section, names in before.items() if after.get(section) != names}
    if not replaced:
        return
    kept: dict[str, set[str]] = {}
    for path in sorted(review_dir(layout).glob(f"{SNAPSHOT}-*.json")):
        try:
            snapshot = held_records(snapshot_stack(path, layout.folder))
        except (OSError, ValueError):
            continue
        for section, names in snapshot.items():
            kept.setdefault(section, set()).update(names)
    removed: list[str] = []
    for section, names in replaced.items():
        keep = {*after.get(section, ()), *kept.get(section, ())}
        for name in names:
            folder = layout.deformable_dir(section) / name
            if name not in keep and folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(layout.relative(folder))
    if removed:
        logger.info("Removed %d replaced deformation record(s): %s", len(removed), removed)
