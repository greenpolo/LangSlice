"""The most memory a piece of work adds while it runs: the process's resident memory and
PyTorch's GPU memory, above what they held when it began."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Callable, Generator
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import psutil

SAMPLE_S = 0.02


@dataclass(frozen=True)
class Peak:
    """What one piece of work added at most, in bytes: resident memory (read every
    :data:`SAMPLE_S`) and the GPU memory PyTorch reserved, its CUDA context left out."""

    ram_bytes: int = 0
    gpu_bytes: int = 0

    def __add__(self, other: Peak) -> Peak:
        return Peak(self.ram_bytes + other.ram_bytes, self.gpu_bytes + other.gpu_bytes)


@dataclass
class Sampled:
    """A block's :class:`Peak`, filled in when the block ends."""

    peak: Peak = Peak()


def _cuda() -> ModuleType | None:
    """``torch.cuda`` when torch is loaded and CUDA is in use in this process."""
    torch = sys.modules.get("torch")
    with contextlib.suppress(AttributeError, RuntimeError):
        if torch is not None and torch.cuda.is_initialized():
            return torch.cuda
    return None


@contextlib.contextmanager
def sampled() -> Generator[Sampled, None, None]:
    """Measure the block; other work in the process meanwhile counts too, so the peak is at most
    too high, never too low."""
    process = psutil.Process()
    start_ram = highest = process.memory_info().rss
    cuda = _cuda()
    if cuda is not None:
        cuda.reset_peak_memory_stats()
    start_gpu = 0 if cuda is None else int(cuda.memory_reserved())
    done = threading.Event()

    def watch() -> None:
        nonlocal highest
        while not done.wait(SAMPLE_S):
            highest = max(highest, process.memory_info().rss)

    watcher = threading.Thread(target=watch, name="peak-memory", daemon=True)
    watcher.start()
    found = Sampled()
    try:
        yield found
    finally:
        done.set()
        watcher.join()
        highest = max(highest, process.memory_info().rss)
        cuda = _cuda()
        gpu = 0 if cuda is None else int(cuda.max_memory_reserved()) - start_gpu
        found.peak = Peak(max(0, highest - start_ram), max(0, gpu))


def measured_call(
    function: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> tuple[Any, Peak, int]:
    """``function(*args, **kwargs)``, the :class:`Peak` it added and the process it ran in."""
    with sampled() as found:
        value = function(*args, **kwargs)
    return value, found.peak, os.getpid()
