"""The gate of one job's state among the threads of one process: many readers or one writer.

Processes share no lock: each write replaces whole files and saves only the sections it
changed (:mod:`langslice.job.stack_files`).
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator


class _Turns:
    """Many readers or one writer among the threads of one process."""

    def __init__(self) -> None:
        self._changed = threading.Condition(threading.Lock())
        self._writer: int | None = None
        self._writes = 0
        self._reads: dict[int, int] = {}

    def _free_for(self, me: int) -> bool:
        return self._writer in (None, me) and not any(
            count for thread, count in self._reads.items() if thread != me
        )

    def write(self, timeout_s: float | None = None) -> bool:
        """Become the writer; False when *timeout_s* ran out first."""
        me = threading.get_ident()
        with self._changed:
            kept = self._reads.pop(me, 0)
            if not self._changed.wait_for(lambda: self._free_for(me), timeout_s):
                if kept:
                    self._reads[me] = kept
                return False
            self._writer = me
            self._writes += 1
            if kept:
                self._reads[me] = kept
            return True

    def done_writing(self) -> None:
        """Let one write go; the gate opens when the writer's last one has."""
        with self._changed:
            self._writes -= 1
            if self._writes == 0:
                self._writer = None
            self._changed.notify_all()

    def read(self) -> None:
        """Become a reader, once no other thread writes."""
        me = threading.get_ident()
        with self._changed:
            self._changed.wait_for(lambda: self._writer in (None, me))
            self._reads[me] = self._reads.get(me, 0) + 1

    def done_reading(self) -> None:
        """Let one read go."""
        me = threading.get_ident()
        with self._changed:
            left = self._reads.get(me, 0) - 1
            if left > 0:
                self._reads[me] = left
            else:
                self._reads.pop(me, None)
            self._changed.notify_all()


class StateGate:
    """Many reading threads or one writing thread of a job's state (reentrant in a thread)."""

    def __init__(self) -> None:
        self._turns = _Turns()
        self._owner: int | None = None
        self._depth = 0

    def held_here(self) -> bool:
        """Whether the calling thread is the writer."""
        return self._owner == threading.get_ident()

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        """Be the one writer for the block (reentrant in this thread)."""
        self._turns.write()
        self._owner = threading.get_ident()
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
            self._turns.done_writing()

    @contextlib.contextmanager
    def shared(self) -> Iterator[None]:
        """Read beside the other readers; only a writing thread is kept out."""
        self._turns.read()
        try:
            yield
        finally:
            self._turns.done_reading()

    @contextlib.contextmanager
    def alone_if_free(self) -> Iterator[bool]:
        """Keep the other threads out if none holds the gate now (yields True), else yield
        False; never waits."""
        if not self._turns.write(timeout_s=0):
            yield False
            return
        self._owner = threading.get_ident()
        self._depth += 1
        try:
            yield True
        finally:
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
            self._turns.done_writing()
