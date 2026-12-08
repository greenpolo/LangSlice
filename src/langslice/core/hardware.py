"""The machine LangSlice runs on, and how many sections to work on at once.

A per-section step that runs a multithreaded filter (ITK's N4,
Elastix) keeps a fixed thread count per call, because the count changes a
multithreaded filter's last bits. What scales with the machine is how many
sections run at once: :func:`section_workers` divides the processor's cores
by the threads one call takes. :func:`map_sections` runs a step over the
sections on that many threads, in order; a library that holds Python's lock
while it runs (SimpleITK, ITK's Python wrapping) runs in worker processes
instead (``process_pool``, ``kept_process_pool``).
``LANGSLICE_CPU_CORES`` sets the core count by hand (``1`` runs every section
in turn, in this process).

The machine's GPU queue: every process on the machine that works on the GPU
(FireANTs here, STalign, emlddmm and SPOmiAlign through the plugin API, a
script's own sampling of atlas planes) takes a slot of one queue, a set of
file locks, so the work of several jobs, agents and threads shares the GPU
without filling it: :func:`gpu_turn`. :func:`gpu_slots` says how many slots
there are. A fit that still runs out of GPU memory (a process outside the
queue holds it) waits and runs again; :func:`out_of_memory` tells that error.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

from filelock import FileLock, Timeout

CORES_VARIABLE = "LANGSLICE_CPU_CORES"
GIB = 2**30

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_R = TypeVar("_R")


def cpu_cores() -> int:
    """Count the logical cores this process may run on.

    Returns
    -------
    int
        ``LANGSLICE_CPU_CORES`` when it is set to a positive integer, else
        the cores the process's affinity allows (all of them on Windows).
    """
    given = os.environ.get(CORES_VARIABLE, "").strip()
    if given.isdigit() and int(given) > 0:
        return int(given)
    if sys.platform != "win32" and hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def _first_gpu() -> tuple[str | None, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None, 0.0
        name = torch.cuda.get_device_name(0)
        _free, total = torch.cuda.mem_get_info(0)
    except (AssertionError, ImportError, OSError, RuntimeError):
        return None, 0.0
    return name, total / GIB


def memory_gib() -> float | None:
    """The machine's physical memory in GiB; None when the system does not say."""
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            """``MEMORYSTATUSEX`` of the Windows API."""

            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.total_physical / GIB
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
    except (AttributeError, OSError, ValueError):
        return None


def machine_words() -> str:
    """The machine as an agent is told it: cores, memory and the first GPU
    PyTorch can use (its name and memory), or that GPU code runs on the CPU."""
    parts = [f"{cpu_cores()} CPU cores"]
    memory = memory_gib()
    if memory is not None:
        parts.append(f"{memory:.0f} GB of memory")
    name, gpu_gib = _first_gpu()
    if name is None:
        parts.append("no GPU that PyTorch can use, so GPU code runs on the CPU")
    else:
        parts.append(f"one GPU, the {name}, with {gpu_gib:.0f} GB")
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def section_workers(tasks: int, threads_each: int) -> int:
    """Divide the cores among sections.

    Parameters
    ----------
    tasks
        The sections (or other tasks) to work on.
    threads_each
        The threads one of them keeps busy.

    Returns
    -------
    int
        How many to work on at once: the cores over *threads_each*, at most
        *tasks*, at least one.
    """
    if tasks <= 1:
        return 1
    return max(1, min(tasks, cpu_cores() // max(1, threads_each)))


def map_sections(step: Callable[[_T], _R], items: Sequence[_T], threads_each: int) -> list[_R]:
    """Run *step* on each item, :func:`section_workers` at once, on threads.

    Each step runs in a copy of the caller's context, so what the call
    collects in context variables (the pictures a tool drew) sees every
    section. The first exception any step raised is raised once every step
    has finished (no step is left running behind the caller).

    Parameters
    ----------
    step
        The work on one item.
    items
        The items, in order.
    threads_each
        The threads one step keeps busy.

    Returns
    -------
    list
        Each item's result, in order.
    """
    workers = section_workers(len(items), threads_each)
    if workers <= 1:
        return [step(item) for item in items]
    with ThreadPoolExecutor(workers, thread_name_prefix="section") as pool:
        futures = [pool.submit(contextvars.copy_context().run, step, item) for item in items]
    return [future.result() for future in futures]


def _worker_pool(workers: int, *, initializer: Callable[[], None] | None = None) -> Executor | None:
    from langslice.core.workers import WorkerPool

    try:
        return WorkerPool(workers, initializer=initializer)
    except OSError as exc:
        logger.warning("no worker processes (%s): working here", exc)
        return None


@contextlib.contextmanager
def process_pool(tasks: int, *, threads_each: int = 1) -> Generator[Executor | None, None, None]:
    """Start worker processes for one call's tasks.

    The processes are LangSlice's own workers (:class:`langslice.core.workers.WorkerPool`),
    so a task is a module-level function and its arguments are pickled; they
    end with the block.

    Parameters
    ----------
    tasks
        The tasks the call will hand them.
    threads_each
        The threads one task keeps busy (:func:`section_workers`).

    Yields
    ------
    Executor or None
        The pool; None when one process would do, or when processes cannot
        be started here (the caller then runs the tasks itself).
    """
    workers = section_workers(tasks, threads_each)
    pool = _worker_pool(workers) if workers > 1 else None
    if pool is None:
        yield None
        return
    with pool:
        yield pool


def map_processes(
    task: Callable[[_T], _R],
    items: Sequence[_T],
    pool: Executor | None,
) -> list[_R]:
    """Run *task* on each item in *pool*'s processes.

    Parameters
    ----------
    task
        A module-level function of one item.
    items
        The items, in order.
    pool
        The processes (:func:`process_pool`); None runs the items here, and
        so does a pool that broke (a process that died).

    Returns
    -------
    list
        Each item's result, in order.
    """
    if pool is None or len(items) <= 1:
        return [task(item) for item in items]
    try:
        return list(pool.map(task, items))
    except BrokenProcessPool as exc:
        logger.warning("worker processes failed (%s): working here", exc)
        return [task(item) for item in items]


_KEPT_POOLS: dict[str, Executor] = {}
_KEPT_POOLS_LOCK = threading.Lock()


def kept_process_pool(
    name: str,
    *,
    threads_each: int,
    initializer: Callable[[], None] | None = None,
) -> Executor | None:
    """Return the process's kept worker pool *name*, starting it on first use.

    A kept pool lives as long as the process, so its workers load a slow
    library once (*initializer*) for every later call.

    Parameters
    ----------
    name
        The pool's name; one pool per name.
    threads_each
        The threads one task keeps busy: the pool has the cores over that.
    initializer
        A module-level function each worker runs first.

    Returns
    -------
    Executor or None
        The pool; None when one worker would do, or when processes cannot be
        started here.
    """
    workers = cpu_cores() // max(1, threads_each)
    if workers <= 1:
        return None
    with _KEPT_POOLS_LOCK:
        pool = _KEPT_POOLS.get(name)
        if pool is None:
            pool = _worker_pool(workers, initializer=initializer)
            if pool is not None:
                _KEPT_POOLS[name] = pool
        return pool


def drop_process_pool(name: str, pool: Executor) -> None:
    """Forget the kept pool *name* when it is still *pool* (it broke).

    Parameters
    ----------
    name
        The pool's name (:func:`kept_process_pool`).
    pool
        The pool the caller found broken.
    """
    with _KEPT_POOLS_LOCK:
        if _KEPT_POOLS.get(name) is pool:
            del _KEPT_POOLS[name]
    pool.shutdown(wait=False, cancel_futures=True)


class Threader(Protocol):
    """A library's global default thread count (ITK's and SimpleITK's)."""

    def GetGlobalDefaultNumberOfThreads(self, /) -> int:
        """Return the count."""
        ...

    def SetGlobalDefaultNumberOfThreads(self, count: int, /) -> None:
        """Set the count.

        Parameters
        ----------
        count
            The threads every component built from now on runs on.
        """
        ...


_THREAD_COUNTS: dict[int, list[int]] = {}
_THREAD_COUNTS_LOCK = threading.Lock()


@contextlib.contextmanager
def global_threads(threader: Threader, count: int) -> Generator[None, None, None]:
    """Hold a library's global thread count at *count* while any call runs.

    Several sections' calls on threads overlap; the count before the first
    comes back after the last, so no call sees another's restore.

    Parameters
    ----------
    threader
        The library's thread settings (ITK's ``MultiThreaderBase``,
        SimpleITK's ``ProcessObject``).
    count
        The threads every call runs on.

    Yields
    ------
    None
        While the count is held.
    """
    key = id(threader)
    with _THREAD_COUNTS_LOCK:
        counts = _THREAD_COUNTS.get(key)
        if counts is None:
            before = int(threader.GetGlobalDefaultNumberOfThreads())
            counts = _THREAD_COUNTS[key] = [0, before]
            threader.SetGlobalDefaultNumberOfThreads(count)
        counts[0] += 1
    try:
        yield
    finally:
        with _THREAD_COUNTS_LOCK:
            counts[0] -= 1
            if counts[0] == 0:
                threader.SetGlobalDefaultNumberOfThreads(counts[1])
                del _THREAD_COUNTS[key]


def simpleitk_threader() -> Threader:
    """Return SimpleITK's thread settings, for :func:`global_threads`.

    Some of its filters ignore their own thread count and run on the
    global one.

    Returns
    -------
    Threader
        ``SimpleITK.ProcessObject``.
    """
    import SimpleITK as sitk

    return sitk.ProcessObject


def process_alive(pid: int) -> bool:
    """Whether the process *pid* is running on this machine (signals nothing)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        query_limited = 0x1000
        still_active = 259
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(query_limited, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        finally:
            kernel.CloseHandle(handle)
        return bool(ok) and code.value == still_active
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


GPU_SLOTS_VARIABLE = "LANGSLICE_GPU_SLOTS"
GIB_PER_GPU_FIT = 2.0


@functools.cache
def _gpu_memory_gib() -> float:
    return _first_gpu()[1]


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


GPU_LOCK = Path(
    os.environ.get("LANGSLICE_GPU_LOCK")
    or Path.home() / ".cache" / "langslice-stalign" / "gpu.lock"
)
OOM_RETRIES = 4
OOM_WAIT_S = 5.0


@dataclass
class GpuTurn:
    """How long a fit waited for its turn on the GPU (:func:`gpu_turn`)."""

    waited_s: float = 0.0


GPU_SLOT_POLL_S = 0.2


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


GPU_DEVICE = "cuda"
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
    free slot.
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
