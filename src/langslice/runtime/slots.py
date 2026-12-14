"""The machine's slots: one queue of the cores and one of the GPU, shared by
every LangSlice process.

Several agents run LangSlice at once, and each process sizes its work to the
whole machine, so their fits together would ask for several times the cores
and the GPU there are. Work takes slots of the resource it keeps busy while
it runs (:func:`turn`): a slot per core it keeps busy, a slot of the GPU per
fit. The slots are lock files, ``cpu.<n>.lock`` (one per core,
:func:`~langslice.runtime.machine.cpu_cores`) and ``gpu.<n>.lock``
(:func:`gpu_slots`), in ``~/.cache/langslice/slots/``
(``LANGSLICE_SLOTS_FOLDER`` moves the folder); a process that ends lets go of
its slots with it. A line lock per resource lets one taker at a time gather
its slots, so a task that needs eight cores is not passed over by ones that
need one. A process that is not computing, such as an agent thinking between
calls, holds no slot.

A fit that still runs out of GPU memory (a process outside the queue holds
it) waits and runs again (:func:`retried_on_oom`).
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

from filelock import FileLock, Timeout

from langslice.runtime.machine import cpu_cores, gpu_memory_gib
from langslice.runtime.monitor import busy_note

Resource = Literal["cpu", "gpu"]

FOLDER_VARIABLE = "LANGSLICE_SLOTS_FOLDER"
GPU_SLOTS_VARIABLE = "LANGSLICE_GPU_SLOTS"
GIB_PER_GPU_FIT = 2.0
GPU_DEVICE = "cuda"
SLOT_POLL_S = 0.05
OOM_RETRIES = 4
OOM_WAIT_S = 5.0

Result = TypeVar("Result")

logger = logging.getLogger(__name__)

_HELD: contextvars.ContextVar[frozenset[Resource]] = contextvars.ContextVar(
    "langslice_slots_held", default=frozenset()
)


def folder() -> Path:
    """The folder of the slots' lock files and lines."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "slots"


def gpu_slots() -> int:
    """Count the fits that may run on the GPU at once.

    Returns
    -------
    int
        ``LANGSLICE_GPU_SLOTS`` when it is set to a positive integer, else
        the first GPU's memory over :data:`GIB_PER_GPU_FIT` (15 on a 32 GB
        GPU), at least one. A fit that still finds the GPU full waits and
        runs again.
    """
    given = os.environ.get(GPU_SLOTS_VARIABLE, "").strip()
    if given.isdigit() and int(given) > 0:
        return int(given)
    return max(1, int(gpu_memory_gib() // GIB_PER_GPU_FIT))


def slot_count(resource: Resource) -> int:
    """The slots *resource* has: the cores, or :func:`gpu_slots`."""
    return cpu_cores() if resource == "cpu" else gpu_slots()


@dataclass
class Turn:
    """The slots a turn took (none inside another turn of its resource) and
    how long it waited for them."""

    slots: int = 0
    waited_s: float = 0.0


def held() -> frozenset[Resource]:
    """The resources this context already holds a turn of."""
    return _HELD.get()


@contextlib.contextmanager
def inside(resources: frozenset[Resource]) -> Generator[None, None, None]:
    """Run as holding turns of *resources* that a caller took.

    Work handed to a thread, a worker process or the engine service runs
    outside its caller's context; the caller's :func:`held` carried along
    keeps nested work from taking a second share or waiting on itself.
    """
    token = _HELD.set(_HELD.get() | resources)
    try:
        yield
    finally:
        _HELD.reset(token)


def _take(resource: Resource, slot: int) -> FileLock | None:
    lock = FileLock(str(folder() / f"{resource}.{slot}.lock"), thread_local=False)
    try:
        lock.acquire(timeout=0)
    except (Timeout, PermissionError):
        return None
    return lock


@contextlib.contextmanager
def turn(resource: Resource, n: int = 1) -> Generator[Turn, None, None]:
    """Take *n* slots of *resource* while the block runs.

    The slots are taken whole: the taker holds the resource's line until it
    has them all, then lets the next taker in. More than the resource has
    takes every slot. A turn taken inside another of the same resource (in
    the same context, or in work a turn's holder handed on, :func:`inside`)
    is the turn it is in: nested work takes no second share and never waits
    on itself. A GPU turn taken while the GPU is busy warns
    (:func:`~langslice.runtime.monitor.busy_note`).

    Yields
    ------
    Turn
        The slots taken and the wait for them.
    """
    taken_turn = Turn()
    if resource in _HELD.get() or n <= 0:
        yield taken_turn
        return
    total = slot_count(resource)
    wanted = max(1, min(n, total))
    folder().mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    taken: dict[int, FileLock] = {}
    with FileLock(str(folder() / f"{resource}.line.lock"), thread_local=False):
        while len(taken) < wanted:
            for slot in range(total):
                if len(taken) == wanted:
                    break
                if slot in taken:
                    continue
                lock = _take(resource, slot)
                if lock is not None:
                    taken[slot] = lock
            if len(taken) < wanted:
                time.sleep(SLOT_POLL_S)
    taken_turn.slots = wanted
    taken_turn.waited_s = time.perf_counter() - started
    if resource == "gpu":
        note = busy_note()
        if note:
            logger.warning(note)
    token = _HELD.set(_HELD.get() | frozenset((resource,)))
    try:
        yield taken_turn
    finally:
        _HELD.reset(token)
        for lock in taken.values():
            lock.release()


def on_gpu(device: object) -> bool:
    """Tell whether *device* (``cpu``, ``cuda``, ``cuda:1`` or a
    ``torch.device``) is a GPU."""
    return str(device).startswith(GPU_DEVICE)


@contextlib.contextmanager
def gpu_turn(device: object) -> Generator[Turn, None, None]:
    """Take a slot of the GPU for work on *device*; work on the CPU takes none.

    ``langslice.gpu_turn``: a script wraps its own torch work in it. It is
    :func:`turn` of the GPU, so a script that holds one and calls an engine
    takes no second slot and never waits on itself.
    """
    if not on_gpu(device):
        yield Turn()
        return
    with turn("gpu") as taken:
        yield taken


GPU_ALLOCATION_FAILURES = (
    "CUDNN_STATUS_INTERNAL_ERROR",
    "CUBLAS_STATUS_ALLOC_FAILED",
)


def out_of_memory(exc: BaseException) -> bool:
    """Tell whether an error is the GPU running out of memory: torch's
    ``OutOfMemoryError``, a kernel's generic CUDA error saying so, and
    cuDNN's and cuBLAS's own allocation failures."""
    text = str(exc)
    if type(exc).__name__ == "OutOfMemoryError" or "out of memory" in text:
        return True
    return any(failure in text for failure in GPU_ALLOCATION_FAILURES)


def retried_on_oom(gpu: bool, call: Callable[[], Result]) -> tuple[Result, int]:
    """Run *call*, again while the GPU is out of memory.

    A process outside the queue can fill the GPU while a fit holds its slot;
    the fit then runs again, up to :data:`OOM_RETRIES` times, after waiting
    :data:`OOM_WAIT_S` times the attempt, with torch's cache emptied first.
    Any other failure, and any failure off the GPU (*gpu* False), is raised.

    Returns
    -------
    tuple
        The call's value and how many times it ran again.
    """
    attempt = 0
    while True:
        try:
            return call(), attempt
        except Exception as exc:
            if not gpu or attempt == OOM_RETRIES or not out_of_memory(exc):
                raise
            import torch

            torch.cuda.empty_cache()
            attempt += 1
            time.sleep(OOM_WAIT_S * attempt)
