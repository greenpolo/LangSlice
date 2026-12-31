"""The machine's slots: one queue of the cores and one of the GPU, shared by all processes."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

from filelock import FileLock, Timeout

from langslice.runtime.machine import GIB, cpu_cores, gpu_memory_gib

Resource = Literal["cpu", "gpu"]

FOLDER_VARIABLE = "LANGSLICE_SLOTS_FOLDER"
GPU_SLOTS_VARIABLE = "LANGSLICE_GPU_SLOTS"
GPU_DEVICE = "cuda"
SLOT_POLL_S = 0.05
OOM_RETRIES = 4
OOM_WAIT_S = 5.0
GPU_ALLOCATION_FAILURES = (
    "out of memory",
    "CUDNN_STATUS_INTERNAL_ERROR",
    "CUBLAS_STATUS_ALLOC_FAILED",
)

Result = TypeVar("Result")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GpuMemory:
    """A GPU slot in GiB: a fit's batches (*fit_gib*) and what its process holds besides
    (*process_gib*: CUDA, libraries, the atlas). Windows spills past the card into system memory
    instead of failing, so batches leave *spare_gib* free (:func:`gpu_room`) and a GPU turn taken
    while another process holds one waits, every *poll_s* for at most *wait_s*, for a slot's
    memory."""

    fit_gib: float = 2.0
    process_gib: float = 1.5
    spare_gib: float = 0.5
    poll_s: float = 0.5
    wait_s: float = 600.0


GPU_MEMORY = GpuMemory()

_HELD: contextvars.ContextVar[frozenset[Resource]] = contextvars.ContextVar(
    "langslice_slots_held", default=frozenset()
)
_GRAPH_CAPTURE = threading.Lock()


def folder() -> Path:
    """The folder of the slots' lock files."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "slots"


def gpu_slots() -> int:
    """The fits that may run on the GPU at once: ``LANGSLICE_GPU_SLOTS``, else the first GPU's
    memory over a slot's, at least one."""
    given = os.environ.get(GPU_SLOTS_VARIABLE, "").strip()
    if given.isdigit() and int(given) > 0:
        return int(given)
    return max(1, int(gpu_memory_gib() // (GPU_MEMORY.fit_gib + GPU_MEMORY.process_gib)))


@dataclass
class Turn:
    """The slots a turn took (none inside another turn of its resource) and how long it waited."""

    slots: int = 0
    waited_s: float = 0.0


def held() -> frozenset[Resource]:
    """The resources this context already holds a turn of."""
    return _HELD.get()


@contextlib.contextmanager
def inside(resources: frozenset[Resource]) -> Generator[None, None, None]:
    """Run as holding the turns of *resources* a caller in another thread or process took, so
    work handed on does not wait on itself."""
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
    """Take *n* slots of *resource* (at most all it has) while the block runs.

    The taker holds the resource's line until it has them all; a GPU turn then waits for the
    card's memory while another process holds a GPU turn (:class:`GpuMemory`). A turn inside
    another of its resource takes nothing."""
    if resource in _HELD.get() or n <= 0:
        yield Turn()
        return
    started = time.perf_counter()
    total = cpu_cores() if resource == "cpu" else gpu_slots()
    wanted = min(n, total)
    folder().mkdir(parents=True, exist_ok=True)
    taken: dict[int, FileLock] = {}
    with FileLock(str(folder() / f"{resource}.line.lock"), thread_local=False):
        while len(taken) < wanted:
            for slot in set(range(total)) - set(taken):
                lock = _take(resource, slot) if len(taken) < wanted else None
                if lock is not None:
                    taken[slot] = lock
            if len(taken) < wanted:
                time.sleep(SLOT_POLL_S)
        if resource == "gpu":
            _wait_for_memory(total, taken)
    token = _HELD.set(_HELD.get() | frozenset((resource,)))
    try:
        yield Turn(slots=len(taken), waited_s=time.perf_counter() - started)
    finally:
        _HELD.reset(token)
        if resource == "gpu":
            release_cached_gpu_memory()
        for lock in taken.values():
            lock.release()


def _wait_for_memory(total: int, taken: dict[int, FileLock]) -> None:
    """Wait until the card has the slots' memory free, while another process holds a GPU turn."""
    need = (GPU_MEMORY.fit_gib * len(taken) + GPU_MEMORY.process_gib) * GIB
    deadline = time.monotonic() + GPU_MEMORY.wait_s
    told = False
    while time.monotonic() < deadline:
        room = gpu_room()
        others = [slot for slot in range(total) if slot not in taken]
        free = [lock for slot in others if (lock := _take("gpu", slot)) is not None]
        for lock in free:
            lock.release()
        if room is None or room >= need or len(free) == len(others):
            return
        if not told:
            logger.warning(
                "waiting for GPU memory: %.1f GB free, a fit takes %.1f GB", room / GIB, need / GIB
            )
            told = True
        time.sleep(GPU_MEMORY.poll_s)


def gpu_room(device: object = GPU_DEVICE) -> int | None:
    """The bytes this process can still take on *device*'s GPU: the driver's free memory plus
    PyTorch's cache, less the spare; None off a GPU or before torch is imported."""
    torch = sys.modules.get("torch")
    if torch is None or not on_gpu(device):
        return None
    try:
        if not torch.cuda.is_available():
            return None
        free, _total = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    except (AttributeError, AssertionError, RuntimeError, TypeError):
        return None
    return max(0, int(free + cached - GPU_MEMORY.spare_gib * GIB))


@contextlib.contextmanager
def capturing_graph() -> Generator[None, None, None]:
    """Hold while this thread captures a CUDA graph: freeing GPU memory or making a cuFFT plan
    in another thread meanwhile fails the capture (:func:`making_fft_plans`)."""
    with _GRAPH_CAPTURE:
        yield


@contextlib.contextmanager
def making_fft_plans(device: object = GPU_DEVICE) -> Generator[None, None, None]:
    """Hold while this thread runs an FFT of a size *device* may not have planned yet (cuFFT
    plans at the first FFT of each size); nothing to wait for on the CPU."""
    if not on_gpu(device):
        yield
        return
    with _GRAPH_CAPTURE:
        yield


def release_cached_gpu_memory() -> None:
    """Hand this process's cached, unused GPU memory back to the driver, so other processes do
    not see the GPU full while it idles; nothing before torch or CUDA is in use."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    with contextlib.suppress(Exception):
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            with _GRAPH_CAPTURE:
                torch.cuda.empty_cache()


def on_gpu(device: object) -> bool:
    """Whether *device* (``cpu``, ``cuda``, ``cuda:1`` or a ``torch.device``) is a GPU."""
    return str(device).startswith(GPU_DEVICE)


@contextlib.contextmanager
def gpu_turn(device: object) -> Generator[Turn, None, None]:
    """``langslice.gpu_turn``: a slot of the GPU for a script's own torch work on *device* (none
    on the CPU); an engine called inside takes no second slot."""
    if not on_gpu(device):
        yield Turn()
        return
    with turn("gpu") as taken:
        yield taken


def out_of_memory(error: BaseException) -> bool:
    """Whether *error* is the GPU running out of memory (torch's, CUDA's, cuDNN's, cuBLAS's)."""
    text = str(error)
    named = type(error).__name__ == "OutOfMemoryError"
    return named or any(failure in text for failure in GPU_ALLOCATION_FAILURES)


def retried_on_oom(call: Callable[[], Result], *, gpu: bool) -> tuple[Result, int]:
    """*call*'s value and its reruns: on the GPU, it runs again while out of memory (another
    process filled it), up to :data:`OOM_RETRIES` times, waiting :data:`OOM_WAIT_S` times the
    attempt with torch's cache emptied; any other failure is raised."""
    attempt = 0
    while True:
        try:
            return call(), attempt
        except Exception as error:
            if not gpu or attempt == OOM_RETRIES or not out_of_memory(error):
                raise
            release_cached_gpu_memory()
            attempt += 1
            time.sleep(OOM_WAIT_S * attempt)
