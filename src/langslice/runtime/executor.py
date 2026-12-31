"""Where LangSlice's work runs (the machine's engine service, threads or kept worker processes)
and the memory it takes there. A task is a module-level function and its arguments, pickled to
cross processes; it runs inside turns of the slots its :class:`Cost` names, wherever it runs."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import pickle
import queue
import secrets
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from multiprocessing.connection import Client, Listener
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import ModuleType
from typing import Any, Generic, Protocol, TypeVar

import psutil
from pydantic import BaseModel, ConfigDict, Field

from langslice.runtime import slots
from langslice.runtime.files import replace_file
from langslice.runtime.machine import cpu_cores
from langslice.runtime.processes import (
    LIBRARY_VARIABLE,
    build,
    child_environment,
    copy_is_release,
    library_copy,
    module_command,
    start_detached,
)

logger = logging.getLogger(__name__)

SWITCH_VARIABLE = "LANGSLICE_SERVICE"
FOLDER_VARIABLE = "LANGSLICE_SERVICE_FOLDER"
KEY_VARIABLE = "LANGSLICE_WORKER_KEY"
_IN_SERVICE_VARIABLE = "LANGSLICE_IN_SERVICE"
WORKER_START_TIMEOUT_S = 300.0
THREAD_VARIABLES: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
UNSENDABLE = (pickle.PicklingError, TypeError, AttributeError)
UNREADABLE = (pickle.UnpicklingError, AttributeError, ImportError, TypeError, ValueError)

_T = TypeVar("_T")
_R = TypeVar("_R")


class Wire(Protocol):
    """One end of a ``multiprocessing.connection`` between LangSlice processes."""

    def send(self, obj: Any, /) -> None: ...
    def recv(self) -> Any: ...
    def send_bytes(self, buf: bytes | memoryview, /) -> None: ...
    def recv_bytes(self) -> bytes: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Cost:
    """The slots a task takes while it runs: *cpu* cores and *gpu* slots; zero takes none (a fit
    that picks its device inside takes its own ``gpu_turn``)."""

    cpu: int = 1
    gpu: int = 0


ONE_CORE = Cost()


@dataclass(frozen=True)
class Done:
    value: Any


@dataclass(frozen=True)
class Raised:
    error: BaseException


Outcome = Done | Raised


@dataclass(frozen=True)
class Turns:
    """The slots a task takes (*cost*) and the resources its caller already holds (*held*)."""

    cost: Cost
    held: frozenset[slots.Resource]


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


_MEASURING: contextvars.ContextVar[list[Peak] | None] = contextvars.ContextVar(
    "langslice_measuring", default=None
)


@contextlib.contextmanager
def measured() -> Generator[list[Peak], None, None]:
    """Measure the block's memory: the list yielded holds, once the block ends, this process's
    :class:`Peak` and one of each task :func:`run` sent to another process inside it."""
    peaks: list[Peak] = []
    token = _MEASURING.set(peaks)
    try:
        with sampled() as here:
            yield peaks
    finally:
        _MEASURING.reset(token)
    peaks.insert(0, here.peak)


@contextlib.contextmanager
def turns(cost: Cost) -> Generator[None, None, None]:
    """Hold *cost*'s slots, the cores first."""
    with slots.turn("cpu", cost.cpu), slots.turn("gpu", cost.gpu):
        yield


def workers_for(items: int, cost: Cost) -> int:
    """How many of *items* run at once: the cores over *cost*'s, between one and *items*."""
    return 1 if items <= 1 else max(1, min(items, cpu_cores() // max(1, cost.cpu)))


def gpu_context_lost(error: BaseException) -> bool:
    """Whether *error* is a CUDA failure after which every later CUDA call in the process fails
    (an illegal instruction or memory access, a failed launch); running out of memory is not."""
    text = f"{type(error).__name__}: {error}"
    failed = "CUDA error" in text or type(error).__name__ == "AcceleratorError"
    return failed and "out of memory" not in text


def _outcome(
    function: Callable[..., Any], args: Iterable[Any], kwargs: Mapping[str, Any]
) -> Outcome:
    try:
        return Done(function(*args, **kwargs))
    except Exception as error:
        logger.exception("a task failed in LangSlice process %s", os.getpid())
        return Raised(error)


def _send_outcome(connection: Wire, result: Outcome) -> None:
    try:
        connection.send(result)
    except UNSENDABLE as unsent:
        match result:
            case Done():
                text = f"the answer could not be sent back: {type(unsent).__name__}: {unsent}"
            case Raised(error):
                text = f"{type(error).__name__}: {error}"
        connection.send(Raised(RuntimeError(text)))


def _returned(result: Outcome) -> Any:
    match result:
        case Done(value):
            return value
        case Raised(error):
            raise error


def _spawn(
    count: int, extra: Mapping[str, str]
) -> tuple[list[subprocess.Popen[bytes]], list[Wire]]:
    """Start *count* worker processes with *extra* in their environment, each connected back."""
    key = secrets.token_bytes(32)
    listener = Listener(authkey=key)
    command = module_command("langslice.runtime.executor", "worker", str(listener.address))
    environment = child_environment({KEY_VARIABLE: key.hex(), **extra})
    processes = [
        subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=environment
        )
        for _ in range(count)
    ]
    connections: list[Wire] = []

    def accept() -> None:
        with contextlib.suppress(OSError, EOFError):
            while len(connections) < count:
                connections.append(listener.accept())

    accepting = threading.Thread(target=accept, daemon=True)
    accepting.start()
    accepting.join(WORKER_START_TIMEOUT_S)
    listener.close()
    if len(connections) < count:
        for connection in connections:
            connection.close()
        _kill(processes)
        raise OSError("LangSlice's worker processes did not start")
    return processes, connections


def _kill(processes: Iterable[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        if process.poll() is None:
            process.kill()
            process.wait()


class WorkerPool:
    """*workers* LangSlice worker processes; :meth:`call` runs a task in the next free one.

    A worker that dies closes the pool: that call and every later one raise ``BrokenProcessPool``.
    """

    def __init__(self, workers: int, cost: Cost = ONE_CORE) -> None:
        self._cost = cost
        threads = dict.fromkeys(THREAD_VARIABLES, str(max(1, cost.cpu)))
        self._processes, connections = _spawn(max(1, workers), threads)
        self._idle: queue.SimpleQueue[Wire | None] = queue.SimpleQueue()
        for connection in connections:
            self._idle.put(connection)

    def call(self, function: Callable[..., _R], /, *args: Any, **kwargs: Any) -> _R:
        """``function(*args, **kwargs)`` in a free worker, in the pool's turns."""
        try:
            payload = ForkingPickler.dumps((function, args, kwargs))
        except UNSENDABLE as error:
            raise TypeError(f"the task could not be sent to a worker process: {error}") from error
        connection = self._idle.get()
        try:
            if connection is None:
                raise BrokenProcessPool("a LangSlice worker process died")
            with turns(self._cost):
                connection.send(Turns(self._cost, slots.held()))
                connection.send_bytes(payload)
                reply: Outcome = connection.recv()
        except (OSError, EOFError) as error:
            connection = None
            self.close()
            raise BrokenProcessPool("a LangSlice worker process died") from error
        finally:
            self._idle.put(connection)
        return _returned(reply)

    def close(self) -> None:
        """Stop the workers."""
        self._idle.put(None)
        _kill(self._processes)

    def __enter__(self) -> WorkerPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _serve_worker(address: str) -> None:
    """A worker's life: run each task it is sent until the pipe closes or a task loses the GPU."""
    connection = Client(address, authkey=bytes.fromhex(os.environ.pop(KEY_VARIABLE)))
    while True:
        try:
            held: Turns = connection.recv()
            payload = connection.recv_bytes()
        except (EOFError, OSError):
            return
        try:
            function, args, kwargs = pickle.loads(payload)
        except Exception as error:
            logger.exception("a task could not be loaded in LangSlice process %s", os.getpid())
            reply: Outcome = Raised(error)
        else:
            with slots.inside(held.held), turns(held.cost):
                reply = _outcome(function, args, kwargs)
        if isinstance(reply, Raised) and gpu_context_lost(reply.error):
            _send_outcome(connection, reply)
            logger.error("worker %s lost its GPU context; it ends", os.getpid())
            return
        slots.release_cached_gpu_memory()
        _send_outcome(connection, reply)


_KEPT_POOLS: dict[str, WorkerPool | None] = {}
_KEPT_POOLS_LOCK = threading.Lock()
_ALONE: dict[str, threading.Lock] = {}


def _in_kept(name: str, cost: Cost, function: Callable[..., _R], *args: Any, **kwargs: Any) -> _R:
    """Run a task in this process's kept pool *name*, or here, one at a time, when the cores hold
    one worker or none starts; a pool whose worker died is dropped."""
    with _KEPT_POOLS_LOCK:
        alone = _ALONE.setdefault(name, threading.Lock())
        if name not in _KEPT_POOLS:
            workers = cpu_cores() // max(1, cost.cpu)
            try:
                _KEPT_POOLS[name] = WorkerPool(workers, cost) if workers > 1 else None
            except OSError as error:
                logger.warning("no worker processes (%s): working here", error)
                _KEPT_POOLS[name] = None
        pool = _KEPT_POOLS[name]
    if pool is None:
        with alone, turns(cost):
            return function(*args, **kwargs)
    try:
        return pool.call(function, *args, **kwargs)
    except BrokenProcessPool:
        with _KEPT_POOLS_LOCK:
            if _KEPT_POOLS.get(name) is pool:
                del _KEPT_POOLS[name]
        raise


def run(
    function: Callable[..., _R],
    /,
    *args: Any,
    cost: Cost = ONE_CORE,
    keep: str | None = None,
    **kwargs: Any,
) -> _R:
    """Run ``function(*args, **kwargs)`` in *cost*'s turns.

    Without *keep*, in the machine's engine service; here where it is switched off, cannot start
    or dies, cannot read the task (a lambda, a script's own class), or this process's library
    copy (``LANGSLICE_LIBRARY``) differs from the release. With *keep*, in this process's kept
    worker processes of that name (a dead one raises ``BrokenProcessPool``). Inside
    :func:`measured`, the task's memory is measured where it runs.
    """
    peaks = _MEASURING.get()
    if peaks is not None:
        token = _MEASURING.set(None)
        try:
            value, peak, where = run(measured_call, function, *args, cost=cost, keep=keep, **kwargs)
        finally:
            _MEASURING.reset(token)
        if where != os.getpid():
            peaks.append(peak)
        return value
    if keep is not None:
        return _in_kept(keep, cost, function, *args, **kwargs)
    reply = None if _runs_here() else _ask_service(function, args, kwargs, cost)
    if reply is None:
        with turns(cost):
            return function(*args, **kwargs)
    return _returned(reply)


def _ask_service(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], cost: Cost
) -> Outcome | None:
    """The service's outcome of a task; None when the task is to run here."""
    try:
        payload = ForkingPickler.dumps((function, args, kwargs))
    except UNSENDABLE as error:
        logger.info("the task cannot be sent to the engine service (%s); running here", error)
        return None
    try:
        connection = _connected()
    except OSError as error:
        _FAILED_AT[:] = [time.monotonic()]
        logger.warning(
            "the engine service is not reachable, so fits run in this process for the next "
            "%.0f s: %s",
            SERVICE.retry_s,
            error,
        )
        return None
    _FAILED_AT.clear()
    try:
        with contextlib.closing(connection):
            connection.send(TaskHeader(os.getpid(), Turns(cost, slots.held())))
            connection.send_bytes(payload)
            reply: Outcome = connection.recv()
    except (OSError, EOFError) as error:
        logger.warning("the engine service stopped during a task (%s); running here", error)
        return None
    if isinstance(reply, Raised) and isinstance(reply.error, UnreadableTaskError):
        logger.info("the engine service cannot read the task (%s); running here", reply.error)
        return None
    return reply


def map(function: Callable[[_T], _R], items: Iterable[_T], *, cost: Cost = ONE_CORE) -> list[_R]:
    """*function* of each item on threads, each in a copy of the caller's context, as many at once
    as the cores hold for *cost*; results in order, the first error raised once all finished."""
    held = list(items)

    def one(item: _T) -> _R:
        with turns(cost):
            return function(item)

    workers = workers_for(len(held), cost)
    if workers <= 1:
        return [one(item) for item in held]
    with ThreadPoolExecutor(workers, thread_name_prefix="section") as threads:
        futures = [threads.submit(contextvars.copy_context().run, one, item) for item in held]
    return [future.result() for future in futures]


@dataclass(frozen=True)
class _Service:
    """How the service starts, waits and ends: every *check_s* it drops kept objects unused for
    *keep_s* and ends once idle for *idle_exit_s*; a caller that found it unreachable runs its
    tasks itself for *retry_s*."""

    start_timeout_s: float = 120.0
    idle_exit_s: float = 1800.0
    keep_s: float = 600.0
    lost_grace_s: float = 10.0
    retry_s: float = 600.0
    poll_s: float = 0.2
    connect_tries: int = 4
    connect_pause_s: float = 0.1
    backlog: int = 128
    log_lines: int = 12
    check_s: float = 30.0


SERVICE = _Service()
_FAILED_AT: list[float] = []


def folder() -> Path:
    """The folder of the service's address file, start lock and log."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "service"


def _runs_here() -> bool:
    """Whether :func:`run` runs tasks in this process: the service is switched off or was
    unreachable lately, or this process's library copy is edited (the service lacks its code)."""
    if os.environ.get(_IN_SERVICE_VARIABLE) == "1":
        return True
    if os.environ.get(SWITCH_VARIABLE, "on").strip().lower() in ("off", "0", "false"):
        return True
    if _FAILED_AT and time.monotonic() - _FAILED_AT[0] < SERVICE.retry_s:
        return True
    copy = library_copy()
    return copy is not None and not copy_is_release(copy)


def _log_end() -> str:
    log = folder() / "service.log"
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return f"{log}: (no log)"
    return f"the end of {log}:\n" + "\n".join(lines[-SERVICE.log_lines :])


def _address_file() -> Path:
    return folder() / f"address-{build()}.json"


class ServiceGpu(BaseModel):
    """What the service fits on: whether torch *seen* a GPU there, and its GPU slots."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seen: bool
    slots: int


class ServiceAddress(BaseModel):
    """The service's address file: where it listens, its key in hex, its process and its GPU."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    host: str
    port: int
    key: str = Field(pattern=r"^[0-9a-f]{64}$")
    pid: int
    gpu: ServiceGpu | None = None


def _read_address() -> ServiceAddress | None:
    try:
        return ServiceAddress.model_validate_json(_address_file().read_bytes())
    except (OSError, ValueError):
        return None


def _write_address(address: ServiceAddress) -> None:
    written = _address_file().with_suffix(".tmp")
    written.write_text(address.model_dump_json(), encoding="utf-8")
    with contextlib.suppress(OSError):
        written.chmod(0o600)
    replace_file(written, _address_file())


def _ready() -> None:
    """A task of nothing, answered once the service runs tasks."""


def service_gpu() -> ServiceGpu | None:
    """What the engine service fits on, from its address file, so a caller need not load torch to
    count its fits; a service is started when there is none. None where :func:`run` runs here."""
    if _runs_here():
        return None
    found = _read_address()
    if found is None or found.gpu is None:
        run(_ready, cost=Cost(cpu=0))
        found = None if _runs_here() else _read_address()
    return None if found is None else found.gpu


def _connect() -> Wire | None:
    found = _read_address()
    if found is None:
        return None
    for attempt in range(SERVICE.connect_tries):
        try:
            return Client((found.host, found.port), authkey=bytes.fromhex(found.key))
        except (OSError, EOFError):
            if attempt + 1 < SERVICE.connect_tries:
                time.sleep(SERVICE.connect_pause_s * (attempt + 1))
    return None


def _connected() -> Wire:
    """A connection to the running service, starting one when there is none."""
    connection = _connect()
    if connection is not None:
        return connection
    from filelock import FileLock

    folder().mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder() / f"start-{build()}.lock"), timeout=SERVICE.start_timeout_s):
        connection = _connect()
        if connection is not None:
            return connection
        started = _start()
        deadline = time.monotonic() + SERVICE.start_timeout_s
        while time.monotonic() < deadline:
            connection = _connect()
            if connection is not None:
                return connection
            code = started.poll()
            if code is not None:
                raise OSError(f"the engine service ended at start (exit code {code}); {_log_end()}")
            time.sleep(SERVICE.poll_s)
    raise OSError(
        f"the engine service wrote no address in {SERVICE.start_timeout_s:.0f} s; {_log_end()}"
    )


def _start() -> subprocess.Popen[bytes]:
    """Start the service as a process of its own that outlives this one."""
    return start_detached(
        module_command("langslice.runtime.executor", "service"),
        folder() / "service.log",
        without=(LIBRARY_VARIABLE,),
    )


@dataclass(frozen=True)
class TaskHeader:
    """What a caller sends the service before its task's bytes."""

    caller: int
    turns: Turns


@dataclass(frozen=True)
class ServiceTask:
    """A caller's task, read, for the service to run."""

    connection: Wire
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    turns: Turns


class UnreadableTaskError(RuntimeError):
    """A task the engine service could not read (it cannot import it); its caller runs it."""


@dataclass
class FairQueue(Generic[_T]):
    """Tasks in one line per caller, taken from each line in turn; *running* counts those taken
    and not yet :meth:`done`."""

    lines: OrderedDict[int, deque[_T]] = field(default_factory=OrderedDict)
    ready: threading.Condition = field(default_factory=threading.Condition)
    running: int = 0

    def put(self, caller: int, task: _T) -> None:
        with self.ready:
            self.lines.setdefault(caller, deque()).append(task)
            self.ready.notify()

    def take(self, timeout: float | None = None) -> _T | None:
        """The first task of the next caller's line, or None when *timeout* passes with none."""
        with self.ready:
            if not self.ready.wait_for(lambda: bool(self.lines), timeout):
                return None
            caller, line = self.lines.popitem(last=False)
            if len(line) > 1:
                self.lines[caller] = line
            self.running += 1
            return line.popleft()

    def done(self) -> None:
        with self.ready:
            self.running -= 1

    def busy(self) -> bool:
        with self.ready:
            return self.running > 0 or bool(self.lines)


_KEPT: dict[Hashable, tuple[Any, float]] = {}
_KEPT_LOCK = threading.Lock()


def kept(key: Hashable, load: Callable[[], _R]) -> _R:
    """The object *load* makes, kept under *key* until unused for :data:`SERVICE` ``keep_s``.
    A model kept on the GPU holds its memory while kept."""
    with _KEPT_LOCK:
        if key in _KEPT:
            value = _KEPT[key][0]
            _KEPT[key] = (value, time.monotonic())
            return value
    value = load()
    with _KEPT_LOCK:
        _KEPT[key] = (value, time.monotonic())
    return value


def let_go_idle(now: float | None = None) -> int:
    """Drop every kept object unused for :data:`SERVICE` ``keep_s``; the count dropped."""
    moment = time.monotonic() if now is None else now
    with _KEPT_LOCK:
        idle = [key for key, (_, used) in _KEPT.items() if moment - used >= SERVICE.keep_s]
        for key in idle:
            del _KEPT[key]
    if idle:
        slots.release_cached_gpu_memory()
    return len(idle)


_GPU_LOST = threading.Event()


def _work(tasks: FairQueue[ServiceTask]) -> None:
    """One of the service's threads: run the queue's tasks, one at a time."""
    while True:
        task = tasks.take()
        if task is None:
            continue
        try:
            with slots.inside(task.turns.held), turns(task.turns.cost):
                result = _outcome(task.function, task.args, task.kwargs)
            if isinstance(result, Raised) and gpu_context_lost(result.error):
                _GPU_LOST.set()
            _send_outcome(task.connection, result)
        except (OSError, EOFError):
            logger.info("a caller left before its engine-service task finished")
        finally:
            task.connection.close()
            tasks.done()


def _receive(connection: Wire, tasks: FairQueue[ServiceTask]) -> None:
    """Read one caller's task and put it in its line."""
    try:
        header: TaskHeader = connection.recv()
        function, args, kwargs = pickle.loads(connection.recv_bytes())
    except (*UNREADABLE, EOFError, OSError) as error:
        logger.warning("an engine-service task could not be read: %s", error)
        with contextlib.suppress(OSError):
            connection.send(Raised(UnreadableTaskError(f"the task could not be read: {error}")))
        connection.close()
        return
    task = ServiceTask(connection, function, tuple(args), dict(kwargs), header.turns)
    tasks.put(header.caller, task)


def serve() -> None:
    """The service's life: listen, run tasks fairly, end when idle or after a lost GPU."""
    import torch

    os.environ[_IN_SERVICE_VARIABLE] = "1"
    key = secrets.token_bytes(32)
    listener = Listener(("127.0.0.1", 0), backlog=SERVICE.backlog, authkey=key)
    host, port = listener.address
    folder().mkdir(parents=True, exist_ok=True)
    gpu = ServiceGpu(seen=bool(torch.cuda.is_available()), slots=slots.gpu_slots())
    address = ServiceAddress(host=str(host), port=int(port), key=key.hex(), pid=os.getpid())
    _write_address(address.model_copy(update={"gpu": gpu}))
    tasks: FairQueue[ServiceTask] = FairQueue()
    for _ in range(max(1, gpu.slots)):
        threading.Thread(target=_work, args=(tasks,), daemon=True).start()
    last_task = [time.monotonic()]

    def accept() -> None:
        while True:
            with contextlib.suppress(OSError, EOFError):
                connection = listener.accept()
                last_task[0] = time.monotonic()
                threading.Thread(target=_receive, args=(connection, tasks), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    while not _GPU_LOST.wait(min(SERVICE.keep_s, SERVICE.check_s)):
        let_go_idle()
        if tasks.busy():
            last_task[0] = time.monotonic()
        elif time.monotonic() - last_task[0] >= SERVICE.idle_exit_s:
            break
    _withdraw_address()
    if _GPU_LOST.is_set():
        logger.error("a task lost the engine service's GPU context; the service ends")
        deadline = time.monotonic() + SERVICE.lost_grace_s
        while tasks.running and time.monotonic() < deadline:
            time.sleep(SERVICE.poll_s)
    listener.close()


def _withdraw_address() -> None:
    """Remove the address file when it is this process's, so the next caller starts a service."""
    found = _read_address()
    if found is not None and found.pid == os.getpid():
        with contextlib.suppress(OSError):
            _address_file().unlink()


def main(arguments: list[str]) -> None:
    """``service`` serves the machine's engines; ``worker ADDRESS`` is one worker process."""
    match arguments:
        case ["service"]:
            serve()
        case ["worker", address]:
            _serve_worker(address)
        case _:
            raise SystemExit("usage: python -m langslice.runtime.executor service | worker ADDRESS")


if __name__ == "__main__":
    from langslice.runtime import executor

    executor.main(sys.argv[1:])
