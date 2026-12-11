"""The machine LangSlice runs on, and how many sections to work on at once.

A per-section step that runs a multithreaded filter (ITK's N4, Elastix) keeps a
fixed thread count per call, because the count changes a multithreaded
filter's last bits. What scales with the machine is how many sections run at
once: :func:`section_workers` divides the processor's cores by the threads one
call takes. :func:`map_sections` runs a step over the sections on that many
threads, in order; a library that holds Python's lock while it runs
(SimpleITK, ITK's Python wrapping) runs in worker processes instead
(:mod:`langslice.runtime.pool`). ``LANGSLICE_CPU_CORES`` sets the core count by
hand (``1`` runs every section in turn, in this process).

What grows with the machine besides (:class:`MachineScale`): the threads that
open images and run separable filters (:func:`io_threads`), the entries the
in-memory caches keep (:func:`memory_scaled`, by this process's share of the
machine's memory) and the atlas volumes kept on the GPU (:func:`gpu_scaled`,
by its share of the GPU's memory). The share is the memory over the live
LangSlice processes that keep caches (:func:`sharers`), so several agents
running at once keep no more between them than one would alone.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import functools
import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

from langslice.runtime.processes import process_alive

CORES_VARIABLE = "LANGSLICE_CPU_CORES"
SHARERS_FOLDER_VARIABLE = "LANGSLICE_SHARERS_FOLDER"
GIB = 2**30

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


def first_gpu() -> tuple[str | None, float]:
    """The first GPU PyTorch can use: its name and its memory in GiB, or
    ``(None, 0.0)`` when there is none (or no PyTorch)."""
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


@dataclass(frozen=True)
class MachineScale:
    """How caches and thread pools grow with the machine.

    A cache keeps its base count of entries per *gib_per_step* of the
    machine's memory (at least one step, at most *max_steps*): a 128 GB
    machine keeps four times what a 32 GB one does. An atlas volume cache on
    the GPU keeps its base count per *gpu_gib_per_step* of the GPU's memory
    (at least one step, at most *max_steps*). Threads that open images or run
    a separable filter (work that splits without changing a value) take every
    core, up to *max_io_threads*.
    """

    gib_per_step: float = 32.0
    gpu_gib_per_step: float = 16.0
    max_steps: int = 8
    max_io_threads: int = 32


SCALE = MachineScale()


def _steps(gib: float | None, per_step: float) -> int:
    if not gib:
        return 1
    return max(1, min(SCALE.max_steps, round(gib / per_step)))


@functools.cache
def machine_memory_gib() -> float | None:
    """:func:`memory_gib`, read once per process."""
    return memory_gib()


@functools.cache
def gpu_memory_gib() -> float:
    """The first GPU's memory in GiB (0 without one), read once per process."""
    return first_gpu()[1]


def memory_scaled(base: int) -> int:
    """*base* cache entries times the memory steps of this process's share of
    the machine's memory (:class:`MachineScale`, :func:`sharers`)."""
    total = machine_memory_gib()
    share = total / sharers() if total else None
    return base * _steps(share, SCALE.gib_per_step)


def gpu_scaled(base: int) -> int:
    """*base* GPU cache entries times the steps of this process's share of the
    GPU's memory (:class:`MachineScale`, :func:`sharers`)."""
    return base * _steps(gpu_memory_gib() / sharers(), SCALE.gpu_gib_per_step)


SHARERS_COUNT_S = 30.0

_JOINED: list[Path] = []
_COUNT_LOCK = threading.Lock()
_COUNTED: list[float] = []


def sharers_folder() -> Path:
    """The folder where each LangSlice process that keeps caches leaves its
    process id (``LANGSLICE_SHARERS_FOLDER`` moves it)."""
    given = os.environ.get(SHARERS_FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "sharers"


def _leave() -> None:
    for marker in _JOINED:
        with contextlib.suppress(OSError):
            marker.unlink()


def _join() -> None:
    if _JOINED:
        return
    with contextlib.suppress(OSError):
        sharers_folder().mkdir(parents=True, exist_ok=True)
        marker = sharers_folder() / str(os.getpid())
        marker.touch()
        _JOINED.append(marker)
        atexit.register(_leave)


def _count() -> int:
    alive = 0
    with contextlib.suppress(OSError):
        for marker in sharers_folder().iterdir():
            pid = int(marker.name) if marker.name.isdigit() else 0
            if pid == os.getpid() or process_alive(pid):
                alive += 1
                continue
            with contextlib.suppress(OSError):
                marker.unlink()
    return max(1, alive)


def sharers() -> int:
    """Count the live LangSlice processes that keep caches, this one among them.

    A process joins on its first ask and leaves when it ends; a marker left
    by a process that ended without leaving is removed. The count is read
    again at most every :data:`SHARERS_COUNT_S` (caches ask on every insert).

    Returns
    -------
    int
        At least one.
    """
    _join()
    with _COUNT_LOCK:
        now = time.monotonic()
        if not _COUNTED or now - _COUNTED[0] >= SHARERS_COUNT_S:
            _COUNTED[:] = [now, float(_count())]
        return int(_COUNTED[1])


def forget_sharers() -> None:
    """Drop the held count, so the next :func:`sharers` reads the folder."""
    with _COUNT_LOCK:
        _COUNTED.clear()


def io_threads() -> int:
    """Threads for opening images and splitting a separable filter: every
    core, at most ``MachineScale.max_io_threads``."""
    return max(1, min(SCALE.max_io_threads, cpu_cores()))


def machine_words() -> str:
    """The machine as an agent is told it: cores, memory and the first GPU
    PyTorch can use (its name and memory), or that GPU code runs on the CPU."""
    parts = [f"{cpu_cores()} CPU cores"]
    memory = memory_gib()
    if memory is not None:
        parts.append(f"{memory:.0f} GB of memory")
    name, gpu_gib = first_gpu()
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

    Each step runs in a copy of the caller's context, so what the call holds
    in context variables (the picture size it asked for) holds for every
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
