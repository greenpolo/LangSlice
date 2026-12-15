"""Where LangSlice's work runs: a task, with the slots it costs, in the engine
service, on threads, or in worker processes.

A task is a module-level function and its arguments, pickled when it crosses
to another process. It declares what it keeps busy (:class:`Cost`) and runs
inside turns of those slots (:func:`langslice.runtime.slots.turn`), wherever
it runs, so a script that calls ``turn`` itself shares the same slots.

- :func:`run`: one task in the machine's engine service, fair across callers
  (``LANGSLICE_SERVICE=off``, or a service that cannot start, runs it here);
  with *keep*, in this process's kept worker processes of that name.
- :func:`map`: a task over items in this process, as many at once as the
  cores hold for its cost, on threads or (*processes*, *keep*) in worker
  processes.
- :func:`kept`: a slow model loaded once in the process that runs the task
  and kept while it is used.

**Worker processes.** A library that holds Python's lock while it works
(SimpleITK, ITK's Python wrapping) runs several items at once only in
processes of its own, and a library that crashes its process (STalign
changing torch's thread count under another fit) is kept out of the caller's.
:mod:`multiprocessing`'s ``spawn`` starts each worker by running the parent's
main module again, so a script that calls LangSlice without an
``if __name__ == "__main__":`` guard ran itself once per worker. Here each
worker is ``python -m langslice.runtime.executor worker ADDRESS``: it imports
only LangSlice, connects back over an authenticated
:mod:`multiprocessing.connection` pipe, and runs the tasks it is sent, one at
a time. Its standard input is the null device, so no worker waits on the
host's stdin; its numerical libraries use as many threads as the task's cost
has cores. A worker that dies fails its task and the pool
(``BrokenProcessPool``); a kept pool is then started again for the next call.

**The engine service.** One process per LangSlice build
(``python -m langslice.runtime.executor service``) runs the engines' fits for
every script, agent and window on the machine, so the slow parts of an engine
load once (torch and CUDA, the RoMa matcher, :func:`kept`). The first
:func:`run` that finds none starts it, and it ends itself after
:data:`SERVICE` ``idle_exit_s`` with nothing to do. Each caller (a process)
has its own line in its queue (:class:`FairQueue`); the service takes the
next task from each line in turn, so an agent that sends forty sections does
not hold back one that sends one. As many tasks run at once as the GPU has
slots, each on a thread of the service. A task runs in the turns its caller
held when it sent it, so a script that holds a GPU turn and calls an engine
never waits on itself. Where the service cannot be reached or started,
:func:`run` runs the task here and says why in a warning, with the end of the
service's log when it ended at start, and tries the service again after
``retry_s``. Its address and key are in
``~/.cache/langslice/service/address-<build>.json``
(``LANGSLICE_SERVICE_FOLDER`` moves it), readable by the user alone.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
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
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from langslice.runtime import slots
from langslice.runtime.machine import cpu_cores
from langslice.runtime.processes import (
    build,
    child_environment,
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

Outcome = tuple[bool, Any]


class Cost(NamedTuple):
    """The slots a task takes while it runs: *cpu* cores it keeps busy and
    *gpu* slots. Zero of a resource takes no slot of it: a fit that picks its
    device inside takes its own ``gpu_turn``."""

    cpu: int = 1
    gpu: int = 0


ONE_CORE = Cost()


@contextlib.contextmanager
def turns(cost: Cost) -> Generator[None, None, None]:
    """Hold *cost*'s slots (:func:`langslice.runtime.slots.turn`), the cores first."""
    with slots.turn("cpu", cost.cpu), slots.turn("gpu", cost.gpu):
        yield


def workers_for(items: int, cost: Cost) -> int:
    """How many of *items* run at once: the cores over *cost*'s, at most
    *items*, at least one (``LANGSLICE_CPU_CORES=1`` runs them in turn)."""
    if items <= 1:
        return 1
    return max(1, min(items, cpu_cores() // max(1, cost.cpu)))


def _outcome(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Outcome:
    """Run a task here: ``(True, its value)``, or ``(False, the error it raised)``."""
    try:
        return True, function(*args, **kwargs)
    except Exception as error:
        logger.exception("a task failed in LangSlice process %s", os.getpid())
        return False, error


def _send_outcome(connection: Any, result: Outcome) -> None:
    """Send a task's *result* back. A value that cannot be pickled goes back
    as a ``RuntimeError`` saying so; an error that cannot be, as a
    ``RuntimeError`` with its text."""
    try:
        connection.send(result)
    except (pickle.PicklingError, TypeError, AttributeError) as unsent:
        ok, value = result
        text = (
            f"the answer could not be sent back: {type(unsent).__name__}: {unsent}"
            if ok
            else f"{type(value).__name__}: {value}"
        )
        connection.send((False, RuntimeError(text)))


def _returned(result: Outcome) -> Any:
    ok, value = result
    if ok:
        return value
    raise value


@dataclass(frozen=True)
class _PoolTask:
    future: Future[Any]
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    held: frozenset[slots.Resource]


class WorkerPool(Executor):
    """*workers* LangSlice worker processes that run the tasks they are sent,
    one at a time each, every task in *cost*'s turns while its worker runs it.

    A :class:`concurrent.futures.Executor`: a worker that dies breaks the pool
    (``BrokenProcessPool``), as :class:`~concurrent.futures.ProcessPoolExecutor`
    does.
    """

    def __init__(self, workers: int, cost: Cost = ONE_CORE) -> None:
        self._cost = cost
        self._tasks: queue.Queue[_PoolTask | None] = queue.Queue()
        self._broken = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        key = secrets.token_bytes(32)
        listener = Listener(authkey=key)
        extra = {KEY_VARIABLE: key.hex(), **dict.fromkeys(THREAD_VARIABLES, str(max(1, cost.cpu)))}
        command = module_command("langslice.runtime.executor", "worker", str(listener.address))
        self._processes = [
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                env=child_environment(extra),
            )
            for _ in range(max(1, workers))
        ]
        connections: list[Any] = []
        accepting = threading.Thread(
            target=_accept, args=(listener, len(self._processes), connections), daemon=True
        )
        accepting.start()
        accepting.join(WORKER_START_TIMEOUT_S)
        listener.close()
        if len(connections) < len(self._processes):
            for connection in connections:
                connection.close()
            self._kill()
            raise OSError("LangSlice's worker processes did not start")
        self._threads = []
        for connection in connections:
            thread = threading.Thread(
                target=self._serve, args=(connection,), daemon=True, name="langslice-worker"
            )
            thread.start()
            self._threads.append(thread)

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        """Run ``fn(*args, **kwargs)`` in a worker, in the turns this context holds."""
        with self._lock:
            if self._broken.is_set():
                raise BrokenProcessPool("a LangSlice worker process died")
            if self._closed:
                raise RuntimeError("cannot submit to a pool that was shut down")
            future: Future[Any] = Future()
            self._tasks.put(_PoolTask(future, fn, args, kwargs, slots.held()))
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
        self._kill()

    def _serve(self, connection: Any) -> None:
        """One worker's dispatcher: hand it the queued tasks, one at a time."""
        while True:
            task = self._tasks.get()
            if task is None:
                connection.close()
                return
            if not task.future.set_running_or_notify_cancel():
                continue
            try:
                with slots.inside(task.held), turns(self._cost):
                    connection.send((task.function, task.args, task.kwargs, slots.held()))
                    ok, value = connection.recv()
            except (pickle.PicklingError, TypeError, AttributeError) as error:
                task.future.set_exception(
                    TypeError(f"the task could not be sent to a worker process: {error}")
                )
                continue
            except (OSError, EOFError):
                broken = BrokenProcessPool("a LangSlice worker process died")
                self._broken.set()
                task.future.set_exception(broken)
                self._drain(broken)
                return
            if ok:
                task.future.set_result(value)
            else:
                task.future.set_exception(value)

    def _drain(self, error: BaseException | None) -> None:
        while True:
            try:
                task = self._tasks.get_nowait()
            except queue.Empty:
                return
            if task is None:
                continue
            if error is None:
                task.future.cancel()
            elif task.future.set_running_or_notify_cancel():
                task.future.set_exception(error)

    def _kill(self) -> None:
        for process in self._processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def _accept(listener: Listener, count: int, connections: list[Any]) -> None:
    while len(connections) < count:
        try:
            connections.append(listener.accept())
        except (OSError, EOFError):
            return


def _serve_worker(address: str) -> None:
    """A worker's life: connect, then run each task until the pipe closes,
    each in the turns its dispatcher holds for it."""
    key = bytes.fromhex(os.environ.pop(KEY_VARIABLE))
    connection = Client(address, authkey=key)
    while True:
        try:
            function, args, kwargs, held = connection.recv()
        except EOFError:
            return
        with slots.inside(held):
            reply = _outcome(function, args, kwargs)
        _send_outcome(connection, reply)


def _started(workers: int, cost: Cost) -> WorkerPool | None:
    try:
        return WorkerPool(workers, cost)
    except OSError as exc:
        logger.warning("no worker processes (%s): working here", exc)
        return None


_KEPT_POOLS: dict[str, WorkerPool] = {}
_KEPT_POOLS_LOCK = threading.Lock()
_ALONE: dict[str, threading.Lock] = {}


def _kept_pool(name: str, cost: Cost) -> WorkerPool | None:
    """This process's kept worker pool *name*, started on first use with the
    cores over *cost*'s workers; None when one worker would do or none starts."""
    workers = cpu_cores() // max(1, cost.cpu)
    with _KEPT_POOLS_LOCK:
        _ALONE.setdefault(name, threading.Lock())
        if workers <= 1:
            return None
        pool = _KEPT_POOLS.get(name)
        if pool is None:
            pool = _started(workers, cost)
            if pool is not None:
                _KEPT_POOLS[name] = pool
        return pool


def _drop(name: str, pool: WorkerPool) -> None:
    """Forget the kept pool *name* when it is still *pool* (it broke)."""
    with _KEPT_POOLS_LOCK:
        if _KEPT_POOLS.get(name) is pool:
            del _KEPT_POOLS[name]
    pool.shutdown(wait=False, cancel_futures=True)


def _in_kept(name: str, cost: Cost, function: Callable[..., _R], *args: Any, **kwargs: Any) -> _R:
    """Run a task in the kept pool *name*, or here, one at a time, without one.

    A worker that dies fails the task (``BrokenProcessPool``) and the pool is
    dropped, so the next task starts a fresh one; the task is not run here
    instead, where the same crash would take this process down.
    """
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

    Without *keep*, in the machine's engine service; where it is switched
    off, cannot start or dies, here. With *keep*, in this process's kept
    worker processes of that name, which load a slow library once (here, one
    at a time, when the cores hold one worker). An error the task raises is
    raised here; a worker that died raises ``BrokenProcessPool``.
    """
    if keep is not None:
        return _in_kept(keep, cost, function, *args, **kwargs)
    if not switched_on() or _failed_lately():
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
        with connection:
            connection.send((os.getpid(), function, args, kwargs, cost, slots.held()))
            reply = connection.recv()
    except (OSError, EOFError) as error:
        logger.warning("the engine service stopped during a task (%s); running here", error)
        with turns(cost):
            return function(*args, **kwargs)
    return _returned(reply)


def map(
    function: Callable[[_T], _R],
    items: Iterable[_T],
    *,
    cost: Cost = ONE_CORE,
    processes: bool = False,
    keep: str | None = None,
) -> list[_R]:
    """Run *function* on each item, as many at once as the cores hold for
    *cost* (:func:`workers_for`), each item in *cost*'s turns.

    On threads, each in a copy of the caller's context, so what the call
    holds in context variables (the picture size it asked for, its turns)
    holds for every item. With *processes*, in worker processes started for
    this call (a function of a library that holds Python's lock), or here
    when they cannot start; with *keep*, in this process's kept worker
    processes of that name (:func:`run`). The first exception an item raised
    is raised once every item has finished; a worker that died raises
    ``BrokenProcessPool``.

    Returns
    -------
    list
        Each item's result, in order.
    """
    held = list(items)
    if keep is not None:
        if len(held) <= 1:
            return [_in_kept(keep, cost, function, item) for item in held]
        pool = _kept_pool(keep, cost)
        if pool is None:
            return [_in_kept(keep, cost, function, item) for item in held]
        try:
            return list(pool.map(function, held))
        except BrokenProcessPool:
            _drop(keep, pool)
            raise
    workers = workers_for(len(held), cost)
    if workers <= 1:
        return [_in_turns(cost, function, item) for item in held]
    if processes:
        pool = _started(workers, cost)
        if pool is None:
            return [_in_turns(cost, function, item) for item in held]
        with pool:
            return list(pool.map(function, held))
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

    ``start_timeout_s`` is how long a caller waits for a service it started
    to write its address; ``idle_exit_s`` how long the service lives with no
    task; ``keep_s`` how long a kept model stays loaded after its last use;
    ``retry_s`` how long a caller that could not reach the service runs its
    tasks itself before it tries again; ``connect_tries`` and
    ``connect_pause_s`` how often a refused or reset connect is tried again
    before the caller starts a service; ``backlog`` how many callers may wait
    to connect; ``log_lines`` how much of the
    service's log a failed start reports.
    """

    start_timeout_s: float = 120.0
    idle_exit_s: float = 1800.0
    keep_s: float = 600.0
    retry_s: float = 600.0
    poll_s: float = 0.2
    connect_tries: int = 4
    connect_pause_s: float = 0.1
    backlog: int = 128
    log_lines: int = 12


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


def _read_address() -> tuple[tuple[str, int], bytes] | None:
    try:
        found = json.loads(_address_file().read_text(encoding="utf-8"))
        return (str(found["host"]), int(found["port"])), bytes.fromhex(found["key"])
    except (OSError, ValueError, KeyError):
        return None


def _connect(found: tuple[tuple[str, int], bytes] | None) -> Any:
    if found is None:
        return None
    address, key = found
    for attempt in range(SERVICE.connect_tries):
        try:
            return Client(address, authkey=key)
        except (OSError, EOFError):
            if attempt + 1 < SERVICE.connect_tries:
                time.sleep(SERVICE.connect_pause_s * (attempt + 1))
    return None


def _connected() -> Any:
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
    return start_detached(module_command("langslice.runtime.executor", "service"), _log_file())


@dataclass
class _ServiceTask:
    connection: Any
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    cost: Cost
    held: frozenset[slots.Resource]


@dataclass
class FairQueue:
    """Tasks in one line per caller, taken from each line in turn."""

    lines: OrderedDict[int, deque[Any]] = field(default_factory=OrderedDict)
    ready: threading.Condition = field(default_factory=threading.Condition)

    def put(self, caller: int, task: Any) -> None:
        """Add *task* to the end of *caller*'s line."""
        with self.ready:
            self.lines.setdefault(caller, deque()).append(task)
            self.ready.notify()

    def take(self, timeout: float | None = None) -> Any | None:
        """The first task of the next caller's line (that caller then goes to
        the back), or None when *timeout* passes with none."""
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


_KEPT: dict[Any, _Kept] = {}
_KEPT_LOCK = threading.Lock()


def kept(key: Any, load: Callable[[], _R]) -> _R:
    """The object *load* makes, kept under *key* for later calls in this
    process until it goes :data:`SERVICE` ``keep_s`` unused (:func:`let_go_idle`).

    A model kept on the GPU holds its memory while it is kept; the engines
    keep only what is slow to load and fits in one GPU slot.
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
        torch = sys.modules.get("torch")
        if torch is not None:
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()
    return len(idle)


def _work(tasks: FairQueue, busy: list[int], lock: threading.Lock) -> None:
    """One of the service's threads: run the queue's tasks, one at a time."""
    while True:
        task = tasks.take()
        if task is None:
            continue
        with lock:
            busy[0] += 1
        try:
            with slots.inside(task.held), turns(task.cost):
                reply = _outcome(task.function, task.args, task.kwargs)
            try:
                _send_outcome(task.connection, reply)
            except (OSError, EOFError):
                logger.info("a caller left before its engine-service task finished")
            finally:
                task.connection.close()
        finally:
            with lock:
                busy[0] -= 1


UNREADABLE = (
    pickle.UnpicklingError,
    AttributeError,
    ImportError,
    TypeError,
    ValueError,
    EOFError,
    OSError,
)


def _receive(connection: Any, tasks: FairQueue) -> None:
    """Read one caller's task and put it in its line."""
    try:
        caller, function, args, kwargs, cost, held = connection.recv()
    except UNREADABLE as error:
        logger.warning("an engine-service task could not be read: %s", error)
        with contextlib.suppress(OSError):
            connection.send((False, RuntimeError(f"the task could not be read: {error}")))
        connection.close()
        return
    task = _ServiceTask(connection, function, tuple(args), dict(kwargs), Cost(*cost), held)
    tasks.put(int(caller), task)


def serve() -> None:
    """The service's life: listen, run tasks fairly, end when idle."""
    os.environ[_IN_SERVICE_VARIABLE] = "1"
    key = secrets.token_bytes(32)
    listener = Listener(("127.0.0.1", 0), backlog=SERVICE.backlog, authkey=key)
    host, port = listener.address
    folder().mkdir(parents=True, exist_ok=True)
    written = _address_file().with_suffix(".tmp")
    written.write_text(
        json.dumps({"host": host, "port": port, "key": key.hex(), "pid": os.getpid()}),
        encoding="utf-8",
    )
    with contextlib.suppress(OSError):
        written.chmod(0o600)
    written.replace(_address_file())
    tasks = FairQueue()
    busy, lock = [0], threading.Lock()
    for _ in range(max(1, slots.gpu_slots())):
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
        time.sleep(min(SERVICE.keep_s, 30.0))
        let_go_idle()
        with lock:
            working = busy[0] > 0 or len(tasks) > 0
        if working:
            last_task[0] = time.monotonic()
        elif time.monotonic() - last_task[0] >= SERVICE.idle_exit_s:
            break
    with contextlib.suppress(OSError):
        found = json.loads(_address_file().read_text(encoding="utf-8"))
        if found.get("pid") == os.getpid():
            _address_file().unlink()
    listener.close()


def main(arguments: list[str]) -> None:
    """``service`` serves the machine's engines; ``worker ADDRESS`` is one
    worker process."""
    if arguments[:1] == ["service"]:
        serve()
    else:
        _serve_worker(arguments[1])


if __name__ == "__main__":
    from langslice.runtime import executor

    executor.main(sys.argv[1:])
