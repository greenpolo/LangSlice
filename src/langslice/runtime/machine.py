"""The machine LangSlice runs on: its cores, memory and GPU."""

from __future__ import annotations

import atexit
import contextlib
import functools
import os
import sys
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langslice.runtime.processes import process_alive

CORES_VARIABLE = "LANGSLICE_CPU_CORES"
SHARERS_FOLDER_VARIABLE = "LANGSLICE_SHARERS_FOLDER"
OPENBLAS_VARIABLE = "OPENBLAS_NUM_THREADS"
GIB = 2**30


def cpu_cores() -> int:
    """The logical cores this process may run on: ``LANGSLICE_CPU_CORES`` or its affinity's."""
    given = os.environ.get(CORES_VARIABLE, "").strip()
    if given.isdigit() and int(given) > 0:
        return int(given)
    if sys.platform != "win32" and hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def first_gpu() -> tuple[str | None, float]:
    """The first GPU PyTorch can use: its name and memory in GiB, or ``(None, 0.0)``."""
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

    A cache keeps its base count of entries per *gib_per_step* of the machine's memory (one to
    *max_steps* steps); an atlas volume cache on the GPU per *gpu_gib_per_step* of the GPU's
    memory. Threads that open images or run a separable filter take every core, up to
    *max_io_threads*.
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
    """*base* cache entries times the memory steps of this process's share of the machine."""
    total = machine_memory_gib()
    share = total / sharers() if total else None
    return base * _steps(share, SCALE.gib_per_step)


def gpu_scaled(base: int) -> int:
    """*base* GPU cache entries times the steps of this process's share of the GPU's memory."""
    return base * _steps(gpu_memory_gib() / sharers(), SCALE.gpu_gib_per_step)


SHARERS_COUNT_S = 30.0

_JOINED: list[Path] = []
_COUNT_LOCK = threading.Lock()
_COUNTED: list[float] = []


def sharers_folder() -> Path:
    """The folder where each LangSlice process that keeps caches leaves its process id."""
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
    """Count the live LangSlice processes that keep caches, this one among them."""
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
    """Threads for opening images and splitting a separable filter: every core, up to the cap."""
    return max(1, min(SCALE.max_io_threads, cpu_cores()))


def machine_words() -> str:
    """The machine as an agent is told it: cores, memory and the first GPU PyTorch can use."""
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


class Threader(Protocol):
    """A library's global default thread count (ITK's and SimpleITK's)."""

    def GetGlobalDefaultNumberOfThreads(self, /) -> int:
        """Return the count."""
        ...

    def SetGlobalDefaultNumberOfThreads(self, count: int, /) -> None:
        """Set the count the components built from now on run on."""
        ...


_THREAD_COUNTS: dict[int, list[int]] = {}
_THREAD_COUNTS_LOCK = threading.Lock()


@contextlib.contextmanager
def global_threads(threader: Threader, count: int) -> Generator[None, None, None]:
    """Hold a library's global thread count at *count* while any call runs.

    Calls on threads overlap; the count before the first comes back after the last.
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
    """SimpleITK's thread settings (``ProcessObject``), for :func:`global_threads`."""
    import SimpleITK as sitk

    return sitk.ProcessObject


def openblas_on_one_thread() -> None:
    """Run OpenBLAS, numpy's and SciPy's BLAS, on one thread in this process and its children,
    unless ``OPENBLAS_NUM_THREADS`` already says how many.

    LangSlice fits sections on threads, and on Windows OpenBLAS (0.3.30 and 0.3.31) crashes the
    process with an access violation when several Python threads run its threaded routines at
    once. A library loaded later reads the variable; one already loaded is set from this
    thread, the one importing LangSlice, where the setting holds for every thread (set from
    another thread it does not).
    """
    if OPENBLAS_VARIABLE in os.environ:
        return
    os.environ[OPENBLAS_VARIABLE] = "1"
    if "numpy" in sys.modules or "scipy" in sys.modules:
        from threadpoolctl import ThreadpoolController

        ThreadpoolController().select(internal_api="openblas").limit(limits=1)
