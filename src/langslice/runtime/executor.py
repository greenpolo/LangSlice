"""Where LangSlice's work runs: in the engine service, on threads, or in worker processes.

A task is a module-level function and its arguments, pickled when it crosses to another process.
It declares what it keeps busy (:class:`Cost`) and runs inside turns of those slots, wherever it
runs, so a script that calls ``turn`` itself shares the same slots."""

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
import traceback
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from multiprocessing.connection import Client, Listener
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from langslice.runtime import slots
from langslice.runtime.files import replace_file
from langslice.runtime.machine import cpu_cores
from langslice.runtime.peaks import Peak, measured_call, sampled
from langslice.runtime.processes import (
    LIBRARY_VARIABLE,
    build,
    child_environment,
    library_copy,
    library_hash,
    module_command,
    start_detached,
)

logger = logging.getLogger(__name__)

SWITCH_VARIABLE = "LANGSLICE_SERVICE"
FOLDER_VARIABLE = "LANGSLICE_SERVICE_FOLDER"
KEY_VARIABLE = "LANGSLICE_WORKER_KEY"
_IN_SERVICE_VARIABLE = "LANGSLICE_IN_SERVICE"
WORKER_START_TIMEOUT_S = 300.0
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_T = TypeVar("_T")
_R = TypeVar("_R")

Payload = bytes | memoryview


class Wire(Protocol):
    """One end of a connection between LangSlice processes (``multiprocessing.connection``)."""

    def send(self, obj: Any, /) -> None: ...
    def recv(self) -> Any: ...
    def send_bytes(self, buf: Payload, /) -> None: ...
    def recv_bytes(self) -> bytes: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Cost:
    """The slots a task takes while it runs: *cpu* cores it keeps busy and *gpu* slots.

    Zero of a resource takes no slot of it: a fit that picks its device inside takes its own
    ``gpu_turn``."""

    cpu: int = 1
    gpu: int = 0


ONE_CORE = Cost()


@dataclass(frozen=True)
class Done:
    """A task that returned *value*."""

    value: Any


@dataclass(frozen=True)
class Raised:
    """A task that raised *error*."""

    error: BaseException


Outcome = Done | Raised


@dataclass(frozen=True)
class Turns:
    """The slots a task takes (*cost*) and the resources its caller already holds (*held*)."""

    cost: Cost
    held: frozenset[slots.Resource]


_MEASURING: contextvars.ContextVar[list[Peak] | None] = contextvars.ContextVar(
    "langslice_measuring", default=None
)


@contextlib.contextmanager
def measured() -> Generator[list[Peak], None, None]:
    """Measure the block's memory: the list yielded holds, once the block ends, the
    :class:`~langslice.runtime.peaks.Peak` of this process over the block and one of each task
    :func:`run` sent to another process inside it (the engine service, a worker)."""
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
    """Hold *cost*'s slots (:func:`langslice.runtime.slots.turn`), the cores first."""
    with slots.turn("cpu", cost.cpu), slots.turn("gpu", cost.gpu):
        yield


def workers_for(items: int, cost: Cost) -> int:
    """How many of *items* run at once: the cores over *cost*'s, between one and *items*."""
    if items <= 1:
        return 1
    return max(1, min(items, cpu_cores() // max(1, cost.cpu)))


def _outcome(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Outcome:
    """Run a task here: what it returned or raised."""
    try:
        return Done(function(*args, **kwargs))
    except Exception as error:
        logger.exception("a task failed in LangSlice process %s", os.getpid())
        return Raised(error)


def gpu_context_lost(error: BaseException) -> bool:
    """Whether *error* is a CUDA failure that leaves this process's GPU context unusable: after an
    illegal instruction, an illegal memory access or a failed kernel launch, CUDA reports the same
    error on every later call in the process, so no later task there can use the GPU. Running out
    of GPU memory is not one."""
    text = f"{type(error).__name__}: {error}"
    failed = "CUDA error" in text or type(error).__name__ == "AcceleratorError"
    return failed and "out of memory" not in text


def _lost_gpu(result: Outcome) -> bool:
    return isinstance(result, Raised) and gpu_context_lost(result.error)


def _send_outcome(connection: Wire, result: Outcome) -> None:
    """Send a task's *result* back."""
    try:
        connection.send(result)
    except (pickle.PicklingError, TypeError, AttributeError) as unsent:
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
    processes = [
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            env=child_environment({KEY_VARIABLE: key.hex(), **extra}),
        )
        for _ in range(count)
    ]
    connections: list[Wire] = []
    accepting = threading.Thread(target=_accept, args=(listener, count, connections), daemon=True)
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


@dataclass(frozen=True)
class _PoolTask:
    future: Future[Any]
    payload: Payload
    held: frozenset[slots.Resource]


class WorkerPool(Executor):
    """*workers* LangSlice worker processes that run the tasks they are sent, one at a time each.

    Each worker takes the next queued task when it is free. A worker that dies breaks the pool
    (``BrokenProcessPool``).
    """

    def __init__(self, workers: int, cost: Cost = ONE_CORE) -> None:
        self._cost = cost
        self._tasks: queue.SimpleQueue[_PoolTask | None] = queue.SimpleQueue()
        self._broken = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        threads = str(max(1, cost.cpu))
        self._processes, connections = _spawn(
            max(1, workers), dict.fromkeys(THREAD_VARIABLES, threads)
        )
        self._threads = [
            threading.Thread(target=self._serve, args=(c,), daemon=True, name="langslice-worker")
            for c in connections
        ]
        for thread in self._threads:
            thread.start()

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        """Run ``fn(*args, **kwargs)`` in a worker, in the turns this context holds."""
        future: Future[Any] = Future()
        with self._lock:
            if self._broken.is_set():
                raise BrokenProcessPool("a LangSlice worker process died")
            if self._closed:
                raise RuntimeError("cannot submit to a pool that was shut down")
            try:
                payload = ForkingPickler.dumps((fn, args, kwargs))
            except (pickle.PicklingError, TypeError, AttributeError) as error:
                future.set_exception(
                    TypeError(f"the task could not be sent to a worker process: {error}")
                )
                return future
            self._tasks.put(_PoolTask(future, payload, slots.held()))
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Stop the workers once the queued tasks are done (*cancel_futures*: drop them)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if cancel_futures:
            self._drain(None)
        for _ in self._threads:
            self._tasks.put(None)
        if wait:
            for thread in self._threads:
                thread.join()
        _kill(self._processes)

    def _serve(self, connection: Wire) -> None:
        """One worker's dispatcher (:meth:`_dispatch`); it closes the connection at the end."""
        try:
            self._dispatch(connection)
        finally:
            connection.close()

    def _dispatch(self, connection: Wire) -> None:
        """Hand the worker on *connection* the queued tasks, one at a time, until a stop mark."""
        while (task := self._tasks.get()) is not None:
            if not task.future.set_running_or_notify_cancel():
                continue
            try:
                with slots.inside(task.held), turns(self._cost):
                    connection.send(Turns(self._cost, slots.held()))
                    connection.send_bytes(task.payload)
                    reply: Outcome = connection.recv()
            except (OSError, EOFError):
                self._break(task, BrokenProcessPool("a LangSlice worker process died"))
                return
            except (ValueError, LookupError, ImportError, pickle.UnpicklingError) as error:
                self._break(task, error)
                return
            match reply:
                case Done(value):
                    task.future.set_result(value)
                case Raised(error):
                    task.future.set_exception(error)

    def _break(self, task: _PoolTask, error: BaseException) -> None:
        self._broken.set()
        task.future.set_exception(error)
        self._drain(error)

    def _drain(self, error: BaseException | None) -> None:
        """Fail or cancel the queued tasks; the stop marks of :meth:`shutdown` stay queued."""
        stops = 0
        while True:
            try:
                task = self._tasks.get_nowait()
            except queue.Empty:
                break
            if task is None:
                stops += 1
            elif error is None:
                task.future.cancel()
            elif task.future.set_running_or_notify_cancel():
                task.future.set_exception(error)
        for _ in range(stops):
            self._tasks.put(None)


def _accept(listener: Listener, count: int, connections: list[Wire]) -> None:
    while len(connections) < count:
        try:
            connections.append(listener.accept())
        except (OSError, EOFError):
            return


def _run_payload(payload: Payload, turns_held: Turns, copy: Path | None) -> Outcome:
    """Load a task and run it in its turns; a task that does not load is its error (naming the
    copy's file that failed, in a library copy)."""
    try:
        function, args, kwargs = pickle.loads(payload)
    except Exception as error:
        logger.exception("a task could not be loaded in LangSlice process %s", os.getpid())
        return Raised(error if copy is None else _unloadable(error, copy))
    with slots.inside(turns_held.held), turns(turns_held.cost):
        return _outcome(function, args, kwargs)


def _serve_worker(address: str) -> None:
    """A worker's life: connect, then load and run each task until the pipe closes, or until a
    task loses the GPU context. A worker started with ``LANGSLICE_LIBRARY`` runs that copy."""
    copy = _use_library_copy()
    connection = Client(address, authkey=bytes.fromhex(os.environ.pop(KEY_VARIABLE)))
    while True:
        try:
            turns_held: Turns = connection.recv()
            payload = connection.recv_bytes()
        except (EOFError, OSError):
            return
        reply = _run_payload(payload, turns_held, copy)
        if _lost_gpu(reply):
            _send_outcome(connection, reply)
            logger.error("worker %s lost its GPU context; it ends", os.getpid())
            return
        slots.release_cached_gpu_memory()
        _send_outcome(connection, reply)


_KEPT_POOLS: dict[str, WorkerPool] = {}
_KEPT_POOLS_LOCK = threading.Lock()
_ALONE: dict[str, threading.Lock] = {}


def _kept_pool(name: str, cost: Cost) -> WorkerPool | None:
    """This process's kept worker pool *name*; None when one worker would do or none starts."""
    workers = cpu_cores() // max(1, cost.cpu)
    with _KEPT_POOLS_LOCK:
        _ALONE.setdefault(name, threading.Lock())
        if workers <= 1:
            return None
        pool = _KEPT_POOLS.get(name)
        if pool is None:
            try:
                pool = _KEPT_POOLS[name] = WorkerPool(workers, cost)
            except OSError as error:
                logger.warning("no worker processes (%s): working here", error)
        return pool


def _drop(name: str, pool: WorkerPool) -> None:
    """Forget the kept pool *name* when it is still *pool* (it broke)."""
    with _KEPT_POOLS_LOCK:
        if _KEPT_POOLS.get(name) is pool:
            del _KEPT_POOLS[name]
    pool.shutdown(wait=False, cancel_futures=True)


def _in_kept(name: str, cost: Cost, function: Callable[..., _R], *args: Any, **kwargs: Any) -> _R:
    """Run a task in the kept pool *name*, or here, one at a time, without one."""
    pool = _kept_pool(name, cost)
    if pool is None:
        with _ALONE[name], turns(cost):
            return function(*args, **kwargs)
    try:
        return pool.submit(function, *args, **kwargs).result()
    except BrokenProcessPool:
        _drop(name, pool)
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

    Without *keep*, in the machine's engine service; where it is switched off, cannot start or
    dies, or the task cannot be pickled or imported there (a lambda, a script's own class), here.
    A process running its own copy of the library (``LANGSLICE_LIBRARY``) has the service run the
    task in a worker process of that copy; a copy that cannot load the task raises
    :class:`LibraryCopyError`.
    With *keep*, in this process's kept worker processes of that name, which load a slow library
    once (here, one at a time, when the cores hold one worker). An error the task
    raises is raised here; a worker that died raises ``BrokenProcessPool``. Inside
    :func:`measured`, the task's memory is measured in the process it runs in.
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
    if not switched_on() or _failed_lately():
        with turns(cost):
            return function(*args, **kwargs)
    copy = library_copy()
    library = Release() if copy is None else Copy(copy)
    try:
        payload = ForkingPickler.dumps((function, args, kwargs))
    except (pickle.PicklingError, TypeError, AttributeError) as error:
        logger.info("the task cannot be sent to the engine service (%s); running here", error)
        with turns(cost):
            return function(*args, **kwargs)
    try:
        connection = _connected()
    except OSError as error:
        _FAILED_AT[:] = [time.monotonic()]
        logger.warning(
            "the engine service is not reachable, so fits run in this process, "
            "one queue per process, for the next %.0f s: %s",
            SERVICE.retry_s,
            error,
        )
        with turns(cost):
            return function(*args, **kwargs)
    _FAILED_AT.clear()
    try:
        with contextlib.closing(connection):
            connection.send(TaskHeader(os.getpid(), library, Turns(cost, slots.held())))
            connection.send_bytes(payload)
            reply: Outcome = connection.recv()
    except (OSError, EOFError) as error:
        logger.warning("the engine service stopped during a task (%s); running here", error)
        with turns(cost):
            return function(*args, **kwargs)
    if isinstance(reply, Raised) and isinstance(reply.error, UnreadableTaskError):
        logger.info("the engine service cannot read the task (%s); running here", reply.error)
        with turns(cost):
            return function(*args, **kwargs)
    return _returned(reply)


def map(
    function: Callable[[_T], _R],
    items: Iterable[_T],
    *,
    cost: Cost = ONE_CORE,
) -> list[_R]:
    """Run *function* on each item on threads, each in a copy of the caller's context, as many at
    once as the cores hold for *cost*; results in order. The first exception an item raised is
    raised once every item has finished.
    """
    held = list(items)
    workers = workers_for(len(held), cost)
    if workers <= 1:
        return [_in_turns(cost, function, item) for item in held]
    with ThreadPoolExecutor(workers, thread_name_prefix="section") as threads:
        futures = [
            threads.submit(contextvars.copy_context().run, _in_turns, cost, function, item)
            for item in held
        ]
    return [future.result() for future in futures]


def _in_turns(cost: Cost, function: Callable[[_T], _R], item: _T) -> _R:
    with turns(cost):
        return function(item)


@dataclass(frozen=True)
class _Service:
    """How the service starts, waits and ends.

    It looks for idle kept objects and copy workers, and whether it has been idle for
    *idle_exit_s*, every *check_s* (at most *keep_s*)."""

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


def folder() -> Path:
    """The folder of the service's address file, start lock and log."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "service"


def switched_on() -> bool:
    """Tell whether :func:`run` sends its tasks to the service."""
    if os.environ.get(_IN_SERVICE_VARIABLE) == "1":
        return False
    return os.environ.get(SWITCH_VARIABLE, "on").strip().lower() not in ("off", "0", "false")


_FAILED_AT: list[float] = []


def _failed_lately() -> bool:
    return bool(_FAILED_AT) and time.monotonic() - _FAILED_AT[0] < SERVICE.retry_s


def _log_file() -> Path:
    return folder() / "service.log"


def _log_end() -> str:
    try:
        lines = _log_file().read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no log)"
    return "\n".join(lines[-SERVICE.log_lines :])


def _address_file() -> Path:
    return folder() / f"address-{build()}.json"


class ServiceGpu(BaseModel):
    """What the engine service fits on: whether torch *sees* a GPU there, and how many fits run
    on it at once (:func:`langslice.runtime.slots.gpu_slots`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seen: bool
    slots: int


class ServiceAddress(BaseModel):
    """The service's address file: where it listens, its key in hex, its process and, once it
    has looked, its GPU."""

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
    """Write the service's address file whole, over the one there."""
    written = _address_file().with_suffix(".tmp")
    written.write_text(address.model_dump_json(), encoding="utf-8")
    with contextlib.suppress(OSError):
        written.chmod(0o600)
    replace_file(written, _address_file())


def _gpu_here() -> ServiceGpu:
    import torch

    return ServiceGpu(seen=bool(torch.cuda.is_available()), slots=slots.gpu_slots())


def _read_gpu() -> ServiceGpu | None:
    found = _read_address()
    return None if found is None else found.gpu


def _ready() -> None:
    """A task of nothing: it is answered once the service runs tasks."""


def service_gpu() -> ServiceGpu | None:
    """What the engine service fits on, as its address file says, so that a process whose fits
    run there need not load torch or open the GPU to count them. A service is started when
    there is none. None where :func:`run` runs a task in this process (the service is switched
    off or cannot be reached)."""
    if not switched_on() or _failed_lately():
        return None
    found = _read_gpu()
    if found is None:
        run(_ready, cost=Cost(cpu=0))
        found = None if _failed_lately() else _read_gpu()
    return found


def _connect(found: ServiceAddress | None) -> Wire | None:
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
    connection = _connect(_read_address())
    if connection is not None:
        return connection
    from filelock import FileLock

    folder().mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder() / f"start-{build()}.lock"), timeout=SERVICE.start_timeout_s):
        connection = _connect(_read_address())
        if connection is not None:
            return connection
        started = _start()
        deadline = time.monotonic() + SERVICE.start_timeout_s
        while time.monotonic() < deadline:
            connection = _connect(_read_address())
            if connection is not None:
                return connection
            code = started.poll()
            if code is not None:
                raise OSError(
                    f"the engine service ended at start (exit code {code}); "
                    f"the end of {_log_file()}:\n{_log_end()}"
                )
            time.sleep(SERVICE.poll_s)
    raise OSError(
        f"the engine service wrote no address in {SERVICE.start_timeout_s:.0f} s; "
        f"the end of {_log_file()}:\n{_log_end()}"
    )


def _start() -> subprocess.Popen[bytes]:
    """Start the service as a process of its own that outlives this one."""
    return start_detached(
        module_command("langslice.runtime.executor", "service"),
        _log_file(),
        without=(LIBRARY_VARIABLE,),
    )


@dataclass(frozen=True)
class Release:
    """The library LangSlice runs from."""


@dataclass(frozen=True)
class Copy:
    """An agent's own copy of the library, in the folder *path*."""

    path: Path


Library = Release | Copy


@dataclass(frozen=True)
class TaskHeader:
    """What a caller sends the service before its task's bytes: its process, the library the task
    is of and its turns."""

    caller: int
    library: Library
    turns: Turns


@dataclass(frozen=True)
class RunHere:
    """A task of the release, read, for the service to run itself."""

    connection: Wire
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    turns: Turns


@dataclass(frozen=True)
class RunInCopy:
    """A task of a library copy, left as bytes for a worker of the copy to read."""

    connection: Wire
    copy: Path
    payload: bytes
    turns: Turns


ServiceTask = RunHere | RunInCopy


@dataclass(frozen=True)
class RawReply:
    """A copy worker's reply as the bytes it sent, which the service does not read (its classes
    may be the copy's own)."""

    data: bytes


@dataclass
class FairQueue(Generic[_T]):
    """Tasks in one line per caller, taken from each line in turn."""

    lines: OrderedDict[int, deque[_T]] = field(default_factory=OrderedDict)
    ready: threading.Condition = field(default_factory=threading.Condition)

    def put(self, caller: int, task: _T) -> None:
        """Add *task* to the end of *caller*'s line."""
        with self.ready:
            self.lines.setdefault(caller, deque()).append(task)
            self.ready.notify()

    def take(self, timeout: float | None = None) -> _T | None:
        """The first task of the next caller's line, or None when *timeout* passes with none."""
        with self.ready:
            if not self.ready.wait_for(lambda: bool(self.lines), timeout):
                return None
            caller, line = next(iter(self.lines.items()))
            task = line.popleft()
            del self.lines[caller]
            if line:
                self.lines[caller] = line
            return task

    def __len__(self) -> int:
        with self.ready:
            return sum(len(line) for line in self.lines.values())


@dataclass
class _Kept:
    value: Any
    used: float


_KEPT: dict[Hashable, _Kept] = {}
_KEPT_LOCK = threading.Lock()


def kept(key: Hashable, load: Callable[[], _R]) -> _R:
    """The object *load* makes, kept under *key* for later calls until unused for :data:`SERVICE`
    ``keep_s``.

    A model kept on the GPU holds its memory while it is kept; the engines keep only what is slow
    to load and fits in one GPU slot.
    """
    with _KEPT_LOCK:
        found = _KEPT.get(key)
        if found is not None:
            found.used = time.monotonic()
            return found.value
    value = load()
    with _KEPT_LOCK:
        _KEPT[key] = _Kept(value, time.monotonic())
    return value


def let_go_idle(now: float | None = None) -> int:
    """Drop every kept object unused for :data:`SERVICE` ``keep_s``; the count dropped."""
    moment = time.monotonic() if now is None else now
    with _KEPT_LOCK:
        idle = [key for key, found in _KEPT.items() if moment - found.used >= SERVICE.keep_s]
        for key in idle:
            del _KEPT[key]
    if idle:
        slots.release_cached_gpu_memory()
    return len(idle)


def _answer(task: ServiceTask) -> Outcome | RawReply:
    match task:
        case RunHere(function=function, args=args, kwargs=kwargs, turns=held):
            return _release_outcome(function, args, kwargs, held)
        case RunInCopy(copy=copy, payload=payload, turns=held):
            return _COPIES.run(copy, payload, held)


def _work(tasks: FairQueue[ServiceTask], busy: list[int], lock: threading.Lock) -> None:
    """One of the service's threads: run the queue's tasks, one at a time."""
    while True:
        task = tasks.take()
        if task is None:
            continue
        with lock:
            busy[0] += 1
        try:
            reply = _answer(task)
            if isinstance(reply, RawReply):
                task.connection.send_bytes(reply.data)
            else:
                _send_outcome(task.connection, reply)
        except (OSError, EOFError):
            logger.info("a caller left before its engine-service task finished")
        finally:
            task.connection.close()
            with lock:
                busy[0] -= 1


class UnreadableTaskError(RuntimeError):
    """A task the engine service could not read (it cannot import it); its caller runs it."""


UNREADABLE = (
    pickle.UnpicklingError,
    AttributeError,
    ImportError,
    TypeError,
    ValueError,
    EOFError,
    OSError,
)


def _release_outcome(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], held: Turns
) -> Outcome:
    with slots.inside(held.held), turns(held.cost):
        result = _outcome(function, args, kwargs)
    if _lost_gpu(result):
        _GPU_LOST.set()
    return result


_GPU_LOST = threading.Event()


def _receive(connection: Wire, tasks: FairQueue[ServiceTask]) -> None:
    """Read one caller's task and put it in its line.

    A task of the release is read here; a task of a library copy stays bytes for the copy's
    worker to read."""
    try:
        header: TaskHeader = connection.recv()
        payload = connection.recv_bytes()
        match header.library:
            case Release():
                function, args, kwargs = pickle.loads(payload)
                task: ServiceTask = RunHere(
                    connection, function, tuple(args), dict(kwargs), header.turns
                )
            case Copy(path):
                task = RunInCopy(connection, path, payload, header.turns)
    except UNREADABLE as error:
        logger.warning("an engine-service task could not be read: %s", error)
        with contextlib.suppress(OSError):
            connection.send(Raised(UnreadableTaskError(f"the task could not be read: {error}")))
        connection.close()
        return
    tasks.put(header.caller, task)


class LibraryCopyError(RuntimeError):
    """A task an agent's own library copy could not load or run; it names the copy's file."""


@dataclass(frozen=True)
class _CopyLimits:
    """The worker processes of library copies the service keeps between tasks.

    Each holds what its copy imported (torch and the engines among them), so at most *warm* wait
    for a next task, the least recently used retiring first, and one idle for *idle_s* retires;
    a retiring worker is given *stop_s* to end before it is killed.
    """

    warm: int = 4
    idle_s: float = 300.0
    stop_s: float = 10.0


COPY_WORKERS = _CopyLimits()


class _CopyWorker:
    """One worker process of the library copy *copy* as it hashed to *digest*."""

    def __init__(self, copy: Path, digest: str) -> None:
        self.copy = copy
        self.digest = digest
        self.used = time.monotonic()
        (self.process,), (self.connection,) = _spawn(1, {LIBRARY_VARIABLE: str(copy)})
        logger.info(
            "library copy worker started: copy=%s hash=%s pid=%d",
            copy,
            digest[:12],
            self.process.pid,
        )

    def ask(self, payload: bytes, held: Turns) -> bytes:
        """Run a task in the worker; its reply as the bytes it sent."""
        self.connection.send(held)
        self.connection.send_bytes(payload)
        return self.connection.recv_bytes()

    def stop(self) -> None:
        with contextlib.suppress(OSError):
            self.connection.close()
        try:
            self.process.wait(COPY_WORKERS.stop_s)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        logger.info(
            "library copy worker retired: copy=%s hash=%s pid=%d",
            self.copy,
            self.digest[:12],
            self.process.pid,
        )


class _CopyPool:
    """The service's workers of library copies, one per copy content at a time it is idle.

    A copy whose files hash as before reuses an idle worker of that content, so identical copies
    share one; a worker whose own copy has since hashed anew retires once its task is done.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: list[_CopyWorker] = []
        self._latest: dict[Path, str] = {}

    def run(self, copy: Path, payload: bytes, held: Turns) -> Outcome | RawReply:
        """Run a task of *copy* in one of its workers, which takes the task's turns itself."""
        try:
            worker = self._take(copy, library_hash(copy))
        except OSError as error:
            return Raised(LibraryCopyError(f"the library copy {copy} could not be run: {error}"))
        try:
            reply = worker.ask(payload, held)
        except (OSError, EOFError):
            worker.stop()
            return Raised(BrokenProcessPool(f"the worker process of the library copy {copy} died"))
        self._give_back(worker)
        return RawReply(reply)

    def _take(self, copy: Path, digest: str) -> _CopyWorker:
        with self._lock:
            self._latest[copy] = digest
            retired = self._stale()
            self._idle = [w for w in self._idle if w.process.poll() is None]
            found = next((w for w in reversed(self._idle) if w.digest == digest), None)
            if found is not None:
                self._idle.remove(found)
        for worker in retired:
            worker.stop()
        return found if found is not None else _CopyWorker(copy, digest)

    def _give_back(self, worker: _CopyWorker) -> None:
        with self._lock:
            worker.used = time.monotonic()
            self._idle.append(worker)
            retired = self._stale()
            while len(self._idle) > COPY_WORKERS.warm:
                retired.append(self._idle.pop(0))
        for old in retired:
            old.stop()

    def _stale(self) -> list[_CopyWorker]:
        """Take out the idle workers whose copy has hashed anew since they started."""
        stale = [w for w in self._idle if self._latest.get(w.copy) != w.digest]
        self._idle = [w for w in self._idle if w not in stale]
        return stale

    def let_go_idle(self, now: float | None = None) -> int:
        """Retire every worker idle for :data:`COPY_WORKERS` ``idle_s``; the count retired."""
        moment = time.monotonic() if now is None else now
        with self._lock:
            retired = [w for w in self._idle if moment - w.used >= COPY_WORKERS.idle_s]
            self._idle = [w for w in self._idle if w not in retired]
        for worker in retired:
            worker.stop()
        return len(retired)

    def stop_all(self) -> None:
        with self._lock:
            retired, self._idle = self._idle, []
        for worker in retired:
            worker.stop()


_COPIES = _CopyPool()


def _use_library_copy() -> Path | None:
    """Put this process's library copy, if it runs one, before the release in ``langslice``'s
    package path, so ``langslice.engines`` and the rest import from the copy and
    ``langslice.runtime``, which a copy does not hold, from the release."""
    copy = library_copy()
    if copy is None:
        return None
    place = str(copy / "langslice")
    package_path = sys.modules["langslice"].__path__
    if place not in package_path:
        package_path.insert(0, place)
    return copy


def _unloadable(error: BaseException, copy: Path) -> LibraryCopyError:
    """The error of a task *copy* could not load, naming the copy's file that failed."""
    package = copy / "langslice"
    files = [frame.filename for frame in traceback.extract_tb(error.__traceback__)]
    if isinstance(error, SyntaxError) and error.filename:
        files.append(error.filename)
    inside = [name for name in files if Path(name).resolve().is_relative_to(package)]
    where = inside[-1] if inside else str(package)
    return LibraryCopyError(
        f"the library copy failed to load the task at {where}: {type(error).__name__}: {error}"
    )


def serve() -> None:
    """The service's life: listen, run tasks fairly, end when idle."""
    os.environ[_IN_SERVICE_VARIABLE] = "1"
    key = secrets.token_bytes(32)
    listener = Listener(("127.0.0.1", 0), backlog=SERVICE.backlog, authkey=key)
    host, port = listener.address
    folder().mkdir(parents=True, exist_ok=True)
    address = ServiceAddress(host=str(host), port=int(port), key=key.hex(), pid=os.getpid())
    _write_address(address)
    tasks: FairQueue[ServiceTask] = FairQueue()
    busy, lock = [0], threading.Lock()
    gpu = _gpu_here()
    with contextlib.suppress(OSError):
        _write_address(address.model_copy(update={"gpu": gpu}))
    for _ in range(max(1, gpu.slots)):
        threading.Thread(target=_work, args=(tasks, busy, lock), daemon=True).start()
    last_task = [time.monotonic()]

    def accept() -> None:
        while True:
            try:
                connection = listener.accept()
            except (OSError, EOFError):
                continue
            last_task[0] = time.monotonic()
            threading.Thread(target=_receive, args=(connection, tasks), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    while True:
        if _GPU_LOST.wait(min(SERVICE.keep_s, SERVICE.check_s)):
            _end_after_lost_gpu(busy, lock)
            break
        let_go_idle()
        _COPIES.let_go_idle()
        with lock:
            working = busy[0] > 0 or len(tasks) > 0
        if working:
            last_task[0] = time.monotonic()
        elif time.monotonic() - last_task[0] >= SERVICE.idle_exit_s:
            break
    _COPIES.stop_all()
    _withdraw_address()
    listener.close()


def _withdraw_address() -> None:
    """Remove the service's address file when it is this process's, so no caller connects."""
    found = _read_address()
    if found is not None and found.pid == os.getpid():
        with contextlib.suppress(OSError):
            _address_file().unlink()


def _end_after_lost_gpu(busy: list[int], lock: threading.Lock) -> None:
    """Stop taking tasks once a task lost the service's GPU context: the address goes first, so
    the next caller starts a fresh service, then the tasks still running get *lost_grace_s* to
    send their answers."""
    logger.error("a task lost the engine service's GPU context; the service ends")
    _withdraw_address()
    deadline = time.monotonic() + SERVICE.lost_grace_s
    while time.monotonic() < deadline:
        with lock:
            if busy[0] == 0:
                return
        time.sleep(SERVICE.poll_s)


def main(arguments: list[str]) -> None:
    """``service`` serves the machine's engines; ``worker ADDRESS`` is one worker process (of the
    library copy ``LANGSLICE_LIBRARY`` names, where it is set)."""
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
