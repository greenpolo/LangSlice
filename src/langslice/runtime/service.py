"""LangSlice's engine service: one process per machine that runs the engines' fits.

Every script, agent and window that fits a section sends the fit here
(:func:`run`), so the machine has one queue for its engines and the slow
parts of an engine load once: torch and CUDA, the RoMa matcher, DeepSlice's
network (each kept by :func:`kept` while it is used). The service is
``python -m langslice.runtime.service``; the first :func:`run` that finds none
starts it, and it ends itself after :data:`SERVICE.idle_exit_s` with nothing
to do.

The queue is fair across callers. Each caller (a process) has its own line;
the service takes the next task from each line in turn, so an agent that sends
forty sections does not hold back one that sends one. As many tasks run at
once as the GPU has slots (:func:`langslice.runtime.gpu.gpu_slots`), each on
a thread of the service, and each GPU fit still takes its slot of the machine's
GPU queue (:func:`langslice.runtime.gpu.gpu_turn`).

A task is a module-level function and its arguments, pickled, as the worker
pool takes one (:mod:`langslice.runtime.processes`). Where the service cannot be
reached or started, :func:`run` runs the task in the caller's own process and
says why in a warning, with the end of the service's log when it ended at
start; it tries the service again after :data:`SERVICE.retry_s`.
``LANGSLICE_SERVICE=off`` always runs tasks in the caller's process. Each
LangSlice build (:func:`build`) has its own service, whose address and key are in
``~/.cache/langslice/service/address-<build>.json`` (``LANGSLICE_SERVICE_FOLDER``
moves it), readable by the user alone.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pickle
import secrets
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, TypeVar

from langslice.runtime.gpu import gpu_slots
from langslice.runtime.processes import (
    build,
    module_command,
    outcome,
    returned,
    send_outcome,
    start_detached,
)

logger = logging.getLogger(__name__)

SWITCH_VARIABLE = "LANGSLICE_SERVICE"
FOLDER_VARIABLE = "LANGSLICE_SERVICE_FOLDER"
_IN_SERVICE_VARIABLE = "LANGSLICE_IN_SERVICE"

_R = TypeVar("_R")


@dataclass(frozen=True)
class _Service:
    """How the service starts, waits and ends.

    ``start_timeout_s`` is how long a caller waits for a service it started
    to write its address; ``idle_exit_s`` how long the service lives with no
    task; ``keep_s`` how long a kept model stays loaded after its last use;
    ``retry_s`` how long a caller that could not reach the service runs its
    tasks itself before it tries again; ``log_lines`` how much of the
    service's log a failed start reports.
    """

    start_timeout_s: float = 120.0
    idle_exit_s: float = 1800.0
    keep_s: float = 600.0
    retry_s: float = 600.0
    poll_s: float = 0.2
    log_lines: int = 12


SERVICE = _Service()


def folder() -> Path:
    """The folder of the service's address file and start lock."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "service"


def switched_on() -> bool:
    """Tell whether :func:`run` sends its tasks to the service."""
    if os.environ.get(_IN_SERVICE_VARIABLE) == "1":
        return False
    return os.environ.get(SWITCH_VARIABLE, "on").strip().lower() not in ("off", "0", "false")


def run(function: Callable[..., _R], /, *args: Any, **kwargs: Any) -> _R:
    """Run ``function(*args, **kwargs)`` in the machine's engine service.

    *function* is a module-level function, and it and its arguments are
    pickled. An error the task raises is raised here. Where the service is
    switched off, cannot start or dies, the task runs in this process.
    """
    if not switched_on() or _failed_lately():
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
        return function(*args, **kwargs)
    _FAILED_AT.clear()
    try:
        with connection:
            connection.send((os.getpid(), function, args, kwargs))
            reply = connection.recv()
    except (OSError, EOFError) as error:
        logger.warning("the engine service stopped during a task (%s); running here", error)
        return function(*args, **kwargs)
    return returned(reply)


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
    try:
        return Client(address, authkey=key)
    except (OSError, EOFError):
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
    return start_detached(module_command("langslice.runtime.service"), _log_file())


@dataclass
class _Task:
    connection: Any
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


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
    process until it goes :data:`SERVICE.keep_s` unused (:func:`let_go_idle`).

    A model kept on the GPU holds its memory while it is kept; the engines
    keep only what is slow to load and fits in one GPU slot.
    """
    with _KEPT_LOCK:
        held = _KEPT.get(key)
        if held is not None:
            held.used = time.monotonic()
            return held.value
    value = load()
    with _KEPT_LOCK:
        _KEPT[key] = _Kept(value, time.monotonic())
    return value


def let_go_idle(now: float | None = None) -> int:
    """Drop every kept object unused for :data:`SERVICE.keep_s`; the count dropped."""
    moment = time.monotonic() if now is None else now
    with _KEPT_LOCK:
        idle = [key for key, held in _KEPT.items() if moment - held.used >= SERVICE.keep_s]
        for key in idle:
            del _KEPT[key]
    if idle:
        _empty_gpu_cache()
    return len(idle)


def _empty_gpu_cache() -> None:
    torch = sys.modules.get("torch")
    if torch is not None:
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


def _work(queue: FairQueue, busy: list[int], lock: threading.Lock) -> None:
    """One of the service's threads: run the queue's tasks, one at a time."""
    while True:
        task = queue.take()
        if task is None:
            continue
        with lock:
            busy[0] += 1
        try:
            reply = outcome(task.function, task.args, task.kwargs)
            try:
                send_outcome(task.connection, reply)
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


def _receive(connection: Any, queue: FairQueue) -> None:
    """Read one caller's task and put it in its line."""
    try:
        caller, function, args, kwargs = connection.recv()
    except UNREADABLE as error:
        logger.warning("an engine-service task could not be read: %s", error)
        with contextlib.suppress(OSError):
            connection.send((False, RuntimeError(f"the task could not be read: {error}")))
        connection.close()
        return
    queue.put(int(caller), _Task(connection, function, tuple(args), dict(kwargs)))


def serve() -> None:
    """The service's life: listen, run tasks fairly, end when idle."""
    os.environ[_IN_SERVICE_VARIABLE] = "1"
    key = secrets.token_bytes(32)
    listener = Listener(("127.0.0.1", 0), authkey=key)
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
    queue = FairQueue()
    busy, lock = [0], threading.Lock()
    for _ in range(max(1, gpu_slots())):
        threading.Thread(target=_work, args=(queue, busy, lock), daemon=True).start()
    last_task = [time.monotonic()]

    def accept() -> None:
        while True:
            try:
                connection = listener.accept()
            except (OSError, EOFError):
                continue
            last_task[0] = time.monotonic()
            threading.Thread(target=_receive, args=(connection, queue), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    while True:
        time.sleep(min(SERVICE.keep_s, 30.0))
        let_go_idle()
        with lock:
            working = busy[0] > 0 or len(queue) > 0
        if working:
            last_task[0] = time.monotonic()
        elif time.monotonic() - last_task[0] >= SERVICE.idle_exit_s:
            break
    with contextlib.suppress(OSError):
        found = json.loads(_address_file().read_text(encoding="utf-8"))
        if found.get("pid") == os.getpid():
            _address_file().unlink()
    listener.close()


if __name__ == "__main__":
    serve()
