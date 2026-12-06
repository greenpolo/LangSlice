"""LangSlice's worker processes: a pool that never runs the caller's script again.

A library that holds Python's lock while it works (SimpleITK, ITK's Python
wrapping) runs several sections at once only in processes of its own.
:mod:`multiprocessing`'s ``spawn`` starts each worker by running the parent's
main module again, so a script that calls LangSlice without an
``if __name__ == "__main__":`` guard ran itself once per worker. Here each
worker is ``python -m langslice.core.workers ADDRESS``: it imports only
LangSlice, connects back over an authenticated
:mod:`multiprocessing.connection` pipe, and runs the module-level functions
it is sent. Its standard input is the null device, so no worker waits on the
host's stdin (``langslice.doors.stdio``).

:class:`WorkerPool` is a :class:`concurrent.futures.Executor`: ``submit`` and
``map`` as a process pool has them, and a worker that dies breaks the pool
(``BrokenProcessPool``), as :class:`~concurrent.futures.ProcessPoolExecutor`
does, so a caller falls back to working in its own process.
"""

from __future__ import annotations

import logging
import os
import queue
import secrets
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Executor, Future
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing.connection import Client, Listener
from typing import Any

logger = logging.getLogger(__name__)

KEY_VARIABLE = "LANGSLICE_WORKER_KEY"
START_TIMEOUT_S = 300.0


@dataclass(frozen=True)
class _Task:
    future: Future[Any]
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class WorkerPool(Executor):
    """*workers* LangSlice worker processes, each running *initializer* first
    (a module-level function) and then the tasks it is sent, one at a time."""

    def __init__(self, workers: int, *, initializer: Callable[[], None] | None = None) -> None:
        self._tasks: queue.Queue[_Task | None] = queue.Queue()
        self._broken = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        key = secrets.token_bytes(32)
        listener = Listener(authkey=key)
        environment = {**os.environ, KEY_VARIABLE: key.hex()}
        command = [sys.executable, "-m", "langslice.core.workers", str(listener.address)]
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
            self._tasks.put(_Task(future, fn, args, kwargs))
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
        try:
            result = function(*args, **kwargs)
        except Exception as exc:
            logger.exception("a task failed in a LangSlice worker")
            _send_failure(connection, exc)
            continue
        connection.send((True, result))


def _send_failure(connection: Any, error: Exception) -> None:
    """Send *error* back, or its text when it cannot be pickled."""
    import pickle

    try:
        connection.send((False, error))
    except (pickle.PicklingError, TypeError, AttributeError):
        connection.send((False, RuntimeError(f"{type(error).__name__}: {error}")))


if __name__ == "__main__":
    _serve_worker(sys.argv[1])
