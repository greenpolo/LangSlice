"""The checkpoint: the state file."""

from __future__ import annotations

import os

from langslice.core.jsonable import JsonObject
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JobLayout
from langslice.job.folder.lock import FolderLock
from langslice.job.state_file import stack_from_json, write_checkpoint

Stamp = tuple[int, int, int] | None


def file_stamp(path: str) -> Stamp:
    """A file's identity on disk (inode, size, modification time); None when unreadable."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_ino, info.st_size, info.st_mtime_ns)


def state_from_file(data: JsonObject, path: str | os.PathLike[str]) -> Stack:
    """The stack a state file's JSON holds; ``ValueError`` naming the file and any unknown keys."""
    try:
        return stack_from_json(data)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


class Checkpoints:
    """Write the state file.

    *persist* False writes nothing; *seen* is the state file's stamp taken before it was
    read (None takes it now). ``registration.json`` and the landmark files are written at
    submit and by the ``registration`` export, never here.
    """

    def __init__(
        self,
        state: Stack,
        layout: JobLayout,
        lock: FolderLock,
        *,
        persist: bool,
        seen: Stamp = None,
    ) -> None:
        self.state = state
        self._layout = layout
        self.stamp: Stamp = seen if seen is not None else file_stamp(self.path)
        self._lock = lock
        self._persist = persist

    @property
    def path(self) -> str:
        """The state checkpoint, ``<job folder>/state.json``."""
        return str(self._layout.state_file)

    def write(self) -> None:
        """Write the state (atomically, versioned), under the job folder's lock, with each
        landmark pair's ``stale`` mark brought up to date."""
        from langslice.core.geometry.landmarks import stale

        for section in self.state.slices:
            if section.landmarks is not None:
                pairs = tuple(
                    pair.model_copy(update={"stale": stale(self.state, section, pair)})
                    for pair in section.landmarks.pairs
                )
                section.landmarks = section.landmarks.model_copy(update={"pairs": pairs})
        if not self._persist:
            return
        with self._lock.held():
            write_checkpoint(self.state, self.path)
            self.stamp = file_stamp(self.path)
