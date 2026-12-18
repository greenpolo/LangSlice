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


@dataclass(frozen=True)
class GpuMemory:
    """What a process holds on the GPU while it fits, in GiB, and how a GPU turn waits for it.

    A fit's batches take up to *fit_gib* (:data:`GIB_PER_GPU_FIT`). The process holds *process_gib*
    besides: CUDA's context and libraries and the atlas on the device (about 0.4 and 0.9 for a
    sampler of the 25 um Allen template), so a GPU slot is the two together. Windows does not fail
    an allocation past the card's memory: it moves the overflow into system memory, and the GPU
    then waits on the PCIe bus while it shows full use. So a batch is sized to what the card has
    free when it starts, less *spare_gib* left to the desktop and other programs
    (:func:`fit_bytes`), and a GPU turn taken while another process holds one waits until a slot's
    memory is free, looking every *poll_s*, for at most *wait_s*.
    """

    fit_gib: float = GIB_PER_GPU_FIT
    process_gib: float = 1.5
    spare_gib: float = 0.5
    poll_s: float = 0.5
    wait_s: float = 600.0


GPU_MEMORY = GpuMemory()

logger = logging.getLogger(__name__)

_HELD: contextvars.ContextVar[frozenset[Resource]] = contextvars.ContextVar(
    "langslice_slots_held", default=frozenset()
)


def folder() -> Path:
    """The folder of the slots' lock files and lines."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "slots"


def gpu_slots() -> int:
    """The fits that may run on the GPU at once: ``LANGSLICE_GPU_SLOTS``, else the first GPU's
    memory over a slot's (:class:`GpuMemory`), at least one."""
    given = os.environ.get(GPU_SLOTS_VARIABLE, "").strip()
    if given.isdigit() and int(given) > 0:
        return int(given)
    return max(1, int(gpu_memory_gib() // (GPU_MEMORY.fit_gib + GPU_MEMORY.process_gib)))


def slot_count(resource: Resource) -> int:
    """The slots *resource* has: the cores, or :func:`gpu_slots`."""
    return cpu_cores() if resource == "cpu" else gpu_slots()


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
    """Run as holding turns of *resources* that a caller took.

    Work handed to a thread, a worker process or the engine service runs outside its caller's
    context; this keeps nested work from waiting on itself.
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
    """Take *n* slots of *resource* while the block runs; yields the :class:`Turn`.

    The slots are taken whole, the taker holding the resource's line until it has them all; more
    than the resource has takes every slot. A GPU turn then waits, still holding the line, until
    the card has a slot's memory free for each slot taken, unless no other process holds a GPU
    turn (:class:`GpuMemory`). A turn taken inside another of the same resource is the turn it is
    in. A GPU turn taken while the GPU is busy warns (:func:`~langslice.runtime.monitor.busy_note`).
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
        if resource == "gpu":
            _wait_for_memory(total, taken, wanted)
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
        if resource == "gpu":
            release_cached_gpu_memory()
        for lock in taken.values():
            lock.release()


def _others_hold_gpu(total: int, taken: dict[int, FileLock]) -> bool:
    for slot in range(total):
        if slot in taken:
            continue
        lock = _take("gpu", slot)
        if lock is None:
            return True
        lock.release()
    return False


def _wait_for_memory(total: int, taken: dict[int, FileLock], wanted: int) -> None:
    """Wait until the card has *wanted* slots' memory free, while another process holds a turn."""
    need = (GPU_MEMORY.fit_gib * wanted + GPU_MEMORY.process_gib) * GIB
    deadline = time.monotonic() + GPU_MEMORY.wait_s
    told = False
    while time.monotonic() < deadline:
        room = gpu_room()
        if room is None or room >= need or not _others_hold_gpu(total, taken):
            return
        if not told:
            logger.warning(
                "waiting for GPU memory: %.1f GB free, a fit takes %.1f GB, and other LangSlice "
                "processes hold the rest",
                room / GIB,
                need / GIB,
            )
            told = True
        time.sleep(GPU_MEMORY.poll_s)


def gpu_room(device: object = GPU_DEVICE) -> int | None:
    """The bytes this process can still take on *device*'s GPU without passing the card's memory:
    what the driver counts free, every process's use taken out, plus what this process's PyTorch
    keeps cached, less :class:`GpuMemory`'s spare; None off a GPU or before torch is imported."""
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


def fit_bytes(device: object = GPU_DEVICE) -> int:
    """The bytes one fit's batch may take on *device*: :data:`GIB_PER_GPU_FIT`, or less when
    the card has less free (:func:`gpu_room`)."""
    budget = int(GPU_MEMORY.fit_gib * GIB)
    room = gpu_room(device)
    return budget if room is None else min(budget, room)


_GRAPH_CAPTURE = threading.Lock()


@contextlib.contextmanager
def capturing_graph() -> Generator[None, None, None]:
    """Hold while this thread captures a CUDA graph.

    Freeing GPU memory waits on the whole GPU, and a stream another thread is capturing cannot be
    waited on: the free fails and the capture is lost. :func:`release_cached_gpu_memory` waits
    for a capture to end, and a capture for a release; :func:`making_fft_plans` likewise.
    """
    with _GRAPH_CAPTURE:
        yield


@contextlib.contextmanager
def making_fft_plans(device: object = GPU_DEVICE) -> Generator[None, None, None]:
    """Hold while this thread runs an FFT of a size *device* (a GPU) may not have run before.

    cuFFT makes a plan at the first FFT of each size and keeps it for the process. Making one
    while another thread captures a CUDA graph fails (``CUFFT_INTERNAL_ERROR``) and the capture
    is lost with it, so this waits for a capture to end, and a capture for this
    (:func:`capturing_graph`). On the CPU there is nothing to wait for.
    """
    if not on_gpu(device):
        yield
        return
    with _GRAPH_CAPTURE:
        yield


def release_cached_gpu_memory() -> None:
    """Hand this process's cached, unused GPU memory back to the driver.

    PyTorch keeps what a fit freed so the next one starts quickly, and keeps it while the process
    idles, so other processes see the GPU full at 0% use. Does nothing before torch or CUDA is in
    use here, and waits for a graph another thread is capturing (:func:`capturing_graph`).
    """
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
    """Take a slot of the GPU for work on *device*; work on the CPU takes none.

    ``langslice.gpu_turn``: a script wraps its own torch work in it. It is :func:`turn` of the
    GPU, so a script that holds one and calls an engine takes no second slot.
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
    """Whether an error is the GPU running out of memory (torch's, CUDA's, cuDNN's, cuBLAS's)."""
    text = str(exc)
    if type(exc).__name__ == "OutOfMemoryError" or "out of memory" in text:
        return True
    return any(failure in text for failure in GPU_ALLOCATION_FAILURES)


def retried_on_oom(gpu: bool, call: Callable[[], Result]) -> tuple[Result, int]:
    """Run *call*, again while the GPU is out of memory; returns its value and the reruns.

    A process outside the queue can fill the GPU while a fit holds its slot; the fit then runs
    again, up to :data:`OOM_RETRIES` times, waiting :data:`OOM_WAIT_S` times the attempt, with
    torch's cache emptied first. Any other failure, and any failure off the GPU, is raised.
    """
    attempt = 0
    while True:
        try:
            return call(), attempt
        except Exception as exc:
            if not gpu or attempt == OOM_RETRIES or not out_of_memory(exc):
                raise
            release_cached_gpu_memory()
            attempt += 1
            time.sleep(OOM_WAIT_S * attempt)
