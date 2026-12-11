"""Processes of LangSlice's own: started apart from their caller, told running or
gone, and the one way a task crosses to another process.

A task is a module-level function and its arguments, pickled. The process that
runs it answers ``(True, value)``, or ``(False, error)`` for the error the
function raised (:func:`outcome`, :func:`send_outcome`); the caller gets the
value back or the error raised (:func:`returned`). The worker pool
(:mod:`langslice.runtime.pool`) and the engine service
(:mod:`langslice.runtime.service`) both speak it.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import pickle
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

Outcome = tuple[bool, Any]


@dataclass(frozen=True)
class Detached:
    """The ``subprocess.Popen`` options of a process that runs on past the one
    that started it: a session of its own on Linux and macOS; on Windows a
    process group (``CREATE_NEW_PROCESS_GROUP``) and a console of its own with
    no window (``CREATE_NO_WINDOW``), which no console signal of the caller's
    reaches."""

    creationflags: int
    start_new_session: bool


DETACHED = (
    Detached(creationflags=0x00000200 | 0x08000000, start_new_session=False)
    if sys.platform == "win32"
    else Detached(creationflags=0, start_new_session=True)
)


@functools.cache
def build() -> str:
    """This process's LangSlice build: its Python, its package folder and its
    newest source file's time, hashed. The engine service runs only the tasks
    of callers of its own build, so one started before LangSlice changed is
    never sent a task; the bytecode compiled for scripts is marked per build."""
    package = Path(__file__).resolve().parents[1]
    newest = max((path.stat().st_mtime_ns for path in package.rglob("*.py")), default=0)
    text = f"{Path(sys.executable).resolve()}|{package}|{newest}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def module_command(module: str, *arguments: str) -> list[str]:
    """The command that runs *module* (``python -m``) with this process's Python."""
    return [sys.executable, "-m", module, *arguments]


def child_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """This process's environment for a LangSlice process it starts, with
    this process's LangSlice first on ``PYTHONPATH``.

    A caller that runs a newer LangSlice source than the one its Python has
    installed (a script beside a checkout, ``PYTHONPATH`` set by a harness)
    would otherwise start a child that imports the older one: a module the
    caller names may not exist there, and the child's :func:`build` differs
    from the caller's, so the caller never finds it. An installed LangSlice
    (in ``site-packages``) is the child's own already and is left off.
    """
    root = Path(__file__).resolve().parents[2]
    environment = {**os.environ, **(extra or {})}
    if root.name == "site-packages":
        return environment
    given = [path for path in environment.get("PYTHONPATH", "").split(os.pathsep) if path]
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([str(root), *given]))
    return environment


def start_detached(command: Sequence[str], log: Path) -> subprocess.Popen[bytes]:
    """Start *command* as a process that outlives this one: its standard input
    the null device, its output and errors appended to *log*, the caller's
    LangSlice on its path (:func:`child_environment`)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out:
        return subprocess.Popen(
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=child_environment(),
            creationflags=DETACHED.creationflags,
            start_new_session=DETACHED.start_new_session,
            close_fds=True,
        )


@dataclass(frozen=True)
class _WindowsProcess:
    """The Windows API values :func:`process_alive` reads."""

    query_limited_information: int = 0x1000
    still_active: int = 259
    access_denied: int = 5


WINDOWS_PROCESS = _WindowsProcess()


def process_alive(pid: object) -> bool:
    """Tell whether the process *pid* runs on this machine; it is sent nothing.

    A process that exists but is not this user's to look at counts as running.
    Anything but a positive integer is no process.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel.OpenProcess(WINDOWS_PROCESS.query_limited_information, False, pid)
        if not handle:
            return ctypes.get_last_error() == WINDOWS_PROCESS.access_denied
        try:
            code = ctypes.c_ulong(0)
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == WINDOWS_PROCESS.still_active
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def outcome(function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Outcome:
    """Run a task here: ``(True, its value)``, or ``(False, the error it raised)``."""
    try:
        return True, function(*args, **kwargs)
    except Exception as error:
        logger.exception("a task failed in LangSlice process %s", os.getpid())
        return False, error


def send_outcome(connection: Any, result: Outcome) -> None:
    """Send a task's *result* back over *connection*. A value that cannot be
    pickled goes back as a ``RuntimeError`` saying so; an error that cannot be,
    as a ``RuntimeError`` with its text."""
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


def returned(result: Outcome) -> Any:
    """A task's value, or the error it raised raised here."""
    ok, value = result
    if ok:
        return value
    raise value
