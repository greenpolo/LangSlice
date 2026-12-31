"""The machine LangSlice runs on: its cores, memory and GPU."""

from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass

import psutil

CORES_VARIABLE = "LANGSLICE_CPU_CORES"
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


def memory_gib() -> float:
    """The machine's physical memory in GiB."""
    return psutil.virtual_memory().total / GIB


def free_memory_gib() -> float | None:
    """The memory the system can give new work right now, in GiB; None when it does not say."""
    try:
        return psutil.virtual_memory().available / GIB
    except (OSError, RuntimeError):
        return None


@functools.cache
def gpu_memory_gib() -> float:
    """The first GPU's memory in GiB (0 without one), read once per process."""
    return first_gpu()[1]


@dataclass(frozen=True)
class MachineScale:
    """How caches and thread pools grow with the machine.

    A cache keeps its base count of entries per *gib_per_step* of the memory free now (one to
    *max_steps* steps). A cache kept by its bytes takes a share of the memory free now, of
    *unknown_gib* when the system does not say. Free memory already counts what other
    processes hold. Threads that open images or run a separable filter take every core, up to
    *max_io_threads*.
    """

    gib_per_step: float = 32.0
    max_steps: int = 8
    max_io_threads: int = 32
    unknown_gib: float = 16.0


SCALE = MachineScale()


def memory_scaled(base: int) -> int:
    """*base* cache entries times the steps of the memory free now, never fewer than *base*."""
    free = free_memory_gib()
    steps = round(free / SCALE.gib_per_step) if free else 1
    return base * max(1, min(SCALE.max_steps, steps))


def memory_share_bytes(share: float) -> int:
    """*share* of the memory free now, in bytes."""
    free = free_memory_gib()
    return int((free if free is not None else SCALE.unknown_gib) * GIB * share)


def io_threads() -> int:
    """Threads for opening images and splitting a separable filter: every core, up to the cap."""
    return max(1, min(SCALE.max_io_threads, cpu_cores()))


def machine_words() -> str:
    """The machine as an agent is told it: cores, memory and the first GPU PyTorch can use."""
    name, gpu_gib = first_gpu()
    gpu = (
        "no GPU that PyTorch can use, so GPU code runs on the CPU"
        if name is None
        else f"one GPU, the {name}, with {gpu_gib:.0f} GB"
    )
    return f"{cpu_cores()} CPU cores, {memory_gib():.0f} GB of memory and {gpu}"
