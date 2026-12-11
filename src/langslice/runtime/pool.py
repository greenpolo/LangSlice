"""LangSlice's worker processes: a pool that never runs the caller's script again.

A library that holds Python's lock while it works (SimpleITK, ITK's Python
wrapping) runs several sections at once only in processes of its own.
:mod:`multiprocessing`'s ``spawn`` starts each worker by running the parent's
main module again, so a script that calls LangSlice without an
``if __name__ == "__main__":`` guard ran itself once per worker. Here each
worker is ``python -m langslice.runtime.pool ADDRESS``: it imports only
LangSlice, connects back over an authenticated
:mod:`multiprocessing.connection` pipe, and runs the tasks it is sent
(:mod:`langslice.runtime.processes`). Its standard input is the null device,
so no worker waits on the host's stdin.

:class:`WorkerPool` is a :class:`concurrent.futures.Executor`: ``submit`` and
``map`` as a process pool has them, and a worker that dies breaks the pool
(``BrokenProcessPool``), as :class:`~concurrent.futures.ProcessPoolExecutor`
does, so a caller falls back to working in its own process.
:func:`process_pool` starts one for a call's tasks; :func:`kept_process_pool`
keeps one for the life of the process, so its workers load a slow library
once.

Each task takes its share of the machine's CPU queue while a worker runs it
(:func:`langslice.runtime.cores.cpu_turn`, as many slots as the pool's
*threads_each*), so the pools of every LangSlice process on the machine
together run as many tasks as the cores hold; a pool that waits for slots
holds none. A task submitted from inside a turn runs in that turn.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import secrets
import subprocess
import sys
import threading
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Executor, Future
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing.connection import Client, Listener
from typing import Any, TypeVar

from langslice.runtime.cores import holding_cores, in_turn
from langslice.runtime.machine import cpu_cores, section_workers
from langslice.runtime.processes import (
    child_environment,
    module_command,
    outcome,
    send_outcome,
)

logger = logging.getLogger(__name__)

KEY_VARIABLE = "LANGSLICE_WORKER_KEY"
START_TIMEOUT_S = 300.0
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_T = TypeVar("_T")
_R = TypeVar("_R")


@dataclass(frozen=True)
class _Task:
    future: Future[Any]
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    in_turn: bool


class WorkerPool(Executor):
    """*workers* LangSlice worker processes, each running *initializer* first
    (a module-level function) and then the tasks it is sent, one at a time.

    *threads_each* is how many slots of the machine's CPU queue a task takes
    while it runs (the threads it keeps busy). *threads* is how many threads
    each worker's numerical libraries may use (OpenMP, OpenBLAS, MKL, numexpr,
    set before the worker loads numpy); None leaves them as this process's
    environment has them.
    """

    def __init__(
        self,
        workers: int,
        *,
        threads_each: int = 1,
        initializer: Callable[[], None] | None = None,
        threads: int | None = None,
    ) -> None:
        self._threads_each = max(1, threads_each)
        self._tasks: queue.Queue[_Task | None] = queue.Queue()
        self._broken = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        key = secrets.token_bytes(32)
        listener = Listener(authkey=key)
        extra = {KEY_VARIABLE: key.hex()}
        if threads is not None:
            extra.update(dict.fromkeys(THREAD_VARIABLES, str(max(1, threads))))
        environment = child_environment(extra)
        command = module_command("langslice.runtime.pool", str(listener.address))
        self._processes = [
            subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=environment
            )
            for _ in range(max(1, workers))
        ]
        connections: list[Any] = []
        accepting = threading.Thread(
            target=_accept, args=(listener, len(self._processes), connections), daemon=True
        )
        accepting.start()
        accepting.join(START_TIMEOUT_S)
        listener.close()
        if len(connections) < len(self._processes):
            for connection in connections:
                connection.close()
            self._kill()
            raise OSError("LangSlice's worker processes did not start")
        self._threads = []
        for connection in connections:
            connection.send(initializer)
            thread = threading.Thread(
                target=self._serve, args=(connection,), daemon=True, name="langslice-worker"
            )
            thread.start()
            self._threads.append(thread)

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        """Run ``fn(*args, **kwargs)`` in a worker; *fn* is a module-level function
        and its arguments are pickled."""
        with self._lock:
            if self._broken.is_set():
                raise BrokenProcessPool("a LangSlice worker process died")
            if self._closed:
                raise RuntimeError("cannot submit to a pool that was shut down")
            future: Future[Any] = Future()
            self._tasks.put(_Task(future, fn, args, kwargs, holding_cores()))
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
                with in_turn(task.in_turn, self._threads_each):
                    connection.send((task.function, task.args, task.kwargs))
                    ok, value = connection.recv()
            except (OSError, EOFError):
                broken = BrokenProcessPool("a LangSlice worker process died")
                task.future.set_exception(broken)
                self._broken.set()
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
    """A worker's life: connect, run the initializer, then each task until the pipe closes."""
    key = bytes.fromhex(os.environ.pop(KEY_VARIABLE))
    connection = Client(address, authkey=key)
    initializer = connection.recv()
    if initializer is not None:
        initializer()
    while True:
        try:
            function, args, kwargs = connection.recv()
        except EOFError:
            return
        send_outcome(connection, outcome(function, args, kwargs))


def _started(
    workers: int,
    *,
    threads_each: int,
    initializer: Callable[[], None] | None = None,
    threads: int | None = None,
) -> Executor | None:
    try:
        return WorkerPool(
            workers, threads_each=threads_each, initializer=initializer, threads=threads
        )
    except OSError as exc:
        logger.warning("no worker processes (%s): working here", exc)
        return None


@contextlib.contextmanager
def process_pool(
    tasks: int, *, threads_each: int = 1, threads: int | None = None
) -> Generator[Executor | None, None, None]:
    """Start worker processes for one call's tasks.

    A task is a module-level function and its arguments are pickled; the
    processes end with the block.

    Parameters
    ----------
    tasks
        The tasks the call will hand them.
    threads_each
        The threads one task keeps busy (:func:`langslice.runtime.machine.section_workers`).
    threads
        The threads each worker's numerical libraries may use
        (:class:`WorkerPool`); None leaves them as they are.

    Yields
    ------
    Executor or None
        The pool; None when one process would do, or when processes cannot
        be started here (the caller then runs the tasks itself).
    """
    workers = section_workers(tasks, threads_each)
    pool = _started(workers, threads_each=threads_each, threads=threads) if workers > 1 else None
    if pool is None:
        yield None
        return
    with pool:
        yield pool


def map_processes(
    task: Callable[[_T], _R],
    items: Sequence[_T],
    pool: Executor | None,
) -> list[_R]:
    """Run *task* on each item in *pool*'s processes.

    Parameters
    ----------
    task
        A module-level function of one item.
    items
        The items, in order.
    pool
        The processes (:func:`process_pool`); None runs the items here, and
        so does a pool that broke (a process that died).

    Returns
    -------
    list
        Each item's result, in order.
    """
    if pool is None or len(items) <= 1:
        return [task(item) for item in items]
    try:
        return list(pool.map(task, items))
    except BrokenProcessPool as exc:
        logger.warning("worker processes failed (%s): working here", exc)
        return [task(item) for item in items]


_KEPT_POOLS: dict[str, Executor] = {}
_KEPT_POOLS_LOCK = threading.Lock()


def kept_process_pool(
    name: str,
    *,
    threads_each: int,
    initializer: Callable[[], None] | None = None,
) -> Executor | None:
    """Return the process's kept worker pool *name*, starting it on first use.

    A kept pool lives as long as the process, so its workers load a slow
    library once (*initializer*) for every later call.

    Parameters
    ----------
    name
        The pool's name; one pool per name.
    threads_each
        The threads one task keeps busy: the pool has the cores over that.
    initializer
        A module-level function each worker runs first.

    Returns
    -------
    Executor or None
        The pool; None when one worker would do, or when processes cannot be
        started here.
    """
    workers = cpu_cores() // max(1, threads_each)
    if workers <= 1:
        return None
    with _KEPT_POOLS_LOCK:
        pool = _KEPT_POOLS.get(name)
        if pool is None:
            pool = _started(workers, threads_each=threads_each, initializer=initializer)
            if pool is not None:
                _KEPT_POOLS[name] = pool
        return pool


def drop_process_pool(name: str, pool: Executor) -> None:
    """Forget the kept pool *name* when it is still *pool* (it broke).

    Parameters
    ----------
    name
        The pool's name (:func:`kept_process_pool`).
    pool
        The pool the caller found broken.
    """
    with _KEPT_POOLS_LOCK:
        if _KEPT_POOLS.get(name) is pool:
            del _KEPT_POOLS[name]
    pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    _serve_worker(sys.argv[1])
