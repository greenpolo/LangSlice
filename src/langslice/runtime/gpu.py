"""The machine's GPU queue.

Every process on the machine that works on the GPU (the engines' fits, a
script's own sampling of atlas planes) takes a slot of one queue, a set of
file locks, so the work of several jobs, agents and threads shares the GPU
without filling it: :func:`gpu_turn`. :func:`gpu_slots` says how many slots
there are. A fit that still runs out of GPU memory (a process outside the
queue holds it) waits and runs again; :func:`out_of_memory` tells that error.
"""

from __future__ import annotations

import contextlib
import functools
import os
import threading
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from filelock import FileLock, Timeout

from langslice.runtime.machine import first_gpu

GPU_SLOTS_VARIABLE = "LANGSLICE_GPU_SLOTS"
GIB_PER_GPU_FIT = 2.0
GPU_DEVICE = "cuda"
GPU_SLOT_POLL_S = 0.2
OOM_RETRIES = 4
OOM_WAIT_S = 5.0

Result = TypeVar("Result")

GPU_LOCK = Path(
    os.environ.get("LANGSLICE_GPU_LOCK") or Path.home() / ".cache" / "langslice" / "gpu.lock"
)


@functools.cache
def _gpu_memory_gib() -> float:
    return first_gpu()[1]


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
    return max(1, int(_gpu_memory_gib() // GIB_PER_GPU_FIT))


@dataclass
class GpuTurn:
    """How long a fit waited for its turn on the GPU (:func:`gpu_turn`)."""

    waited_s: float = 0.0


def _slot_file(slot: int) -> Path:
    if slot == 0:
        return GPU_LOCK
    return GPU_LOCK.with_name(f"{GPU_LOCK.stem}.{slot}{GPU_LOCK.suffix}")


def _free_slot(slots: int) -> FileLock | None:
    for slot in range(slots):
        lock = FileLock(str(_slot_file(slot)))
        try:
            lock.acquire(timeout=0)
        except (Timeout, PermissionError):
            continue
        return lock
    return None


_TURN_HELD = threading.local()


def on_gpu(device: object) -> bool:
    """Tell whether *device* is a GPU.

    Parameters
    ----------
    device
        A torch device name: ``cpu``, ``cuda`` or ``cuda:1``.

    Returns
    -------
    bool
        True for ``cuda`` and every numbered GPU.
    """
    return str(device).startswith(GPU_DEVICE)


@contextlib.contextmanager
def gpu_turn(device: object) -> Generator[GpuTurn, None, None]:
    """Take a slot of the GPU queue for a fit on a GPU.

    As many fits run on the GPU at once, across processes and threads, as
    :func:`gpu_slots` gives (``LANGSLICE_GPU_SLOTS``, else the
    GPU's memory over ``GIB_PER_GPU_FIT``); a fit beyond them waits for a
    free slot. The slots are lock files: ``~/.cache/langslice/gpu.lock`` and
    ``gpu.1.lock``, ``gpu.2.lock`` and so on beside it
    (``LANGSLICE_GPU_LOCK`` names the first).
    A turn taken inside another on the same thread (a script that holds a
    turn and samples atlas planes on the GPU) is the turn it is in: it takes
    no second slot, so one slot is enough for nested work.

    Parameters
    ----------
    device
        The torch device the fit runs on (a name or a ``torch.device``); a fit
        on the CPU takes no slot.

    Yields
    ------
    GpuTurn
        How long the fit waited for its slot.
    """
    turn = GpuTurn()
    if not on_gpu(device) or getattr(_TURN_HELD, "by_this_thread", False):
        yield turn
        return
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    lock = _free_slot(gpu_slots())
    while lock is None:
        time.sleep(GPU_SLOT_POLL_S)
        lock = _free_slot(gpu_slots())
    turn.waited_s = time.perf_counter() - started
    _TURN_HELD.by_this_thread = True
    try:
        yield turn
    finally:
        _TURN_HELD.by_this_thread = False
        lock.release()


GPU_ALLOCATION_FAILURES = (
    "CUDNN_STATUS_INTERNAL_ERROR",
    "CUBLAS_STATUS_ALLOC_FAILED",
)


def out_of_memory(exc: BaseException) -> bool:
    """Tell whether an error is the GPU running out of memory.

    Parameters
    ----------
    exc
        The error a fit raised.

    Returns
    -------
    bool
        True for torch's ``OutOfMemoryError``, a kernel's generic CUDA
        error saying so, and cuDNN's and cuBLAS's own allocation failures.
    """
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
