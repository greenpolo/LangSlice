"""The most memory a piece of work adds while it runs: the process's resident memory and
PyTorch's GPU memory, above what they held when it began."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

SAMPLE_S = 0.02


@dataclass(frozen=True)
class Peak:
    """What one piece of work added at most, in bytes: *ram_bytes* of the process's resident
    memory (read every :data:`SAMPLE_S`), *gpu_bytes* of the GPU memory PyTorch's allocator
    reserved. PyTorch's own context on the GPU (about 0.4 GiB a process) is not in it."""

    ram_bytes: int = 0
    gpu_bytes: int = 0

    def __add__(self, other: Peak) -> Peak:
        return Peak(self.ram_bytes + other.ram_bytes, self.gpu_bytes + other.gpu_bytes)


@dataclass
class _Held:
    """The block's reading so far: the peak, filled in when the block ends."""

    peak: Peak = Peak()


def _torch_cuda() -> Any:
    """``torch.cuda`` when torch is loaded and CUDA is in use in this process, else None."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        return torch.cuda if torch.cuda.is_initialized() else None
    except (AttributeError, RuntimeError):
        return None


def _gpu_start() -> int:
    """The GPU memory reserved now, with the peak counter set to it (0 without CUDA)."""
    cuda = _torch_cuda()
    if cuda is None:
        return 0
    cuda.reset_peak_memory_stats()
    return int(cuda.memory_reserved())


def _gpu_peak() -> int:
    cuda = _torch_cuda()
    return 0 if cuda is None else int(cuda.max_memory_reserved())


@contextlib.contextmanager
def sampled() -> Generator[_Held, None, None]:
    """Measure the block: the object yielded holds its :class:`Peak` once the block ends.

    Other work running in the same process at the same time counts too, so the peak is at most
    too high, never too low."""
    import psutil

    process = psutil.Process()
    start_ram = process.memory_info().rss
    start_gpu = _gpu_start()
    highest = [start_ram]
    done = threading.Event()

    def watch() -> None:
        while not done.wait(SAMPLE_S):
            highest[0] = max(highest[0], process.memory_info().rss)

    watcher = threading.Thread(target=watch, name="peak-memory", daemon=True)
    watcher.start()
    held = _Held()
    try:
        yield held
    finally:
        done.set()
        watcher.join()
        highest[0] = max(highest[0], process.memory_info().rss)
        held.peak = Peak(max(0, highest[0] - start_ram), max(0, _gpu_peak() - start_gpu))


def measured_call(function: Any, /, *args: Any, **kwargs: Any) -> tuple[Any, Peak, int]:
    """``function(*args, **kwargs)``, the :class:`Peak` it added and the process it ran in."""
    with sampled() as held:
        value = function(*args, **kwargs)
    return value, held.peak, os.getpid()
