"""The machine's CPU queue.

Several agents run LangSlice at once, and each process sizes its worker pools
to the whole machine, so their fits together would ask for several times the
cores there are. Every task a worker pool runs takes as many slots of one
machine-wide queue as the threads it keeps busy (:func:`cpu_turn`), so the
fits of every process together use the cores once over and the system
schedules what is left (an agent's own numpy, opening images). A process that
is not computing, such as an agent thinking between calls, holds no slot.

The slots are lock files, one per core (:func:`~langslice.runtime.machine.cpu_cores`),
in ``~/.cache/langslice/cpu/`` (``LANGSLICE_CPU_FOLDER`` moves the folder); a
process that ends lets go of its slots with it. One more lock file, the line,
lets one taker at a time gather its slots, so a task that needs eight cores is
not passed over by ones that need one.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock, Timeout

from langslice.runtime.machine import cpu_cores

FOLDER_VARIABLE = "LANGSLICE_CPU_FOLDER"


CPU_SLOT_POLL_S = 0.05

_HOLDING: contextvars.ContextVar[bool] = contextvars.ContextVar("langslice_cpu_turn", default=False)


def folder() -> Path:
    """The folder of the core slots and the line."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "cpu"


@dataclass
class CpuTurn:
    """The slots a task took (:func:`cpu_turn`) and how long it waited for them."""

    cores: int = 0
    waited_s: float = 0.0


def holding_cores() -> bool:
    """Tell whether this context already runs inside a :func:`cpu_turn`."""
    return _HOLDING.get()


def _take(slot: int) -> FileLock | None:
    lock = FileLock(str(folder() / f"core.{slot}.lock"), thread_local=False)
    try:
        lock.acquire(timeout=0)
    except (Timeout, PermissionError):
        return None
    return lock


@contextlib.contextmanager
def cpu_turn(threads: int) -> Generator[CpuTurn, None, None]:
    """Take *threads* slots of the machine's CPU queue while a task runs.

    The slots are taken whole: the taker holds the line until it has them
    all, then lets the next taker in. A turn taken inside another (in the
    same context, or a task a turn's holder handed to a worker pool) is the
    turn it is in, so nested work takes no second share and never waits on
    itself.

    Parameters
    ----------
    threads
        The threads the task keeps busy; more than the machine has takes
        every slot.

    Yields
    ------
    CpuTurn
        The slots taken and the wait for them.
    """
    turn = CpuTurn()
    if _HOLDING.get():
        yield turn
        return
    total = cpu_cores()
    wanted = max(1, min(threads, total))
    folder().mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    taken: dict[int, FileLock] = {}
    with FileLock(str(folder() / "line.lock"), thread_local=False):
        while len(taken) < wanted:
            for slot in range(total):
                if len(taken) == wanted:
                    break
                if slot in taken:
                    continue
                lock = _take(slot)
                if lock is not None:
                    taken[slot] = lock
            if len(taken) < wanted:
                time.sleep(CPU_SLOT_POLL_S)
    turn.cores = wanted
    turn.waited_s = time.perf_counter() - started
    token = _HOLDING.set(True)
    try:
        yield turn
    finally:
        _HOLDING.reset(token)
        for lock in taken.values():
            lock.release()


@contextlib.contextmanager
def in_turn(held: bool, threads: int) -> Generator[None, None, None]:
    """Run inside the turn the caller *held* when it handed the task over, or
    take a turn of *threads* slots when it held none.

    A worker pool's dispatcher runs a task on a thread of its own, outside the
    context of the caller that submitted it; *held* carries that caller's
    :func:`holding_cores` across.
    """
    if held:
        token = _HOLDING.set(True)
        try:
            yield
        finally:
            _HOLDING.reset(token)
        return
    with cpu_turn(threads):
        yield
