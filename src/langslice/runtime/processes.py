"""Processes of LangSlice's own: the command and environment that start one on the caller's
LangSlice, one started apart from its caller, and whether a process still runs.
"""

from __future__ import annotations

import functools
import hashlib
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Detached:
    """The ``subprocess.Popen`` options of a process that runs on past the one that started it.

    A session of its own on Linux and macOS; on Windows a process group and a console of its own
    with no window."""

    creationflags: int
    start_new_session: bool


LIBRARY_VARIABLE = "LANGSLICE_LIBRARY"

DETACHED = (
    Detached(creationflags=0x00000200 | 0x08000000, start_new_session=False)
    if sys.platform == "win32"
    else Detached(creationflags=0, start_new_session=True)
)


@functools.cache
def build() -> str:
    """This process's LangSlice build: its Python, package folder and newest source time, hashed."""
    package = Path(__file__).resolve().parents[1]
    newest = max((path.stat().st_mtime_ns for path in package.rglob("*.py")), default=0)
    text = f"{Path(sys.executable).resolve()}|{package}|{newest}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def library_copy() -> Path | None:
    """The folder holding this process's own copy of the library (``LANGSLICE_LIBRARY``), or
    None when it runs the release."""
    given = os.environ.get(LIBRARY_VARIABLE, "").strip()
    return Path(given).resolve() if given else None


def copy_is_release(copy: Path) -> bool:
    """Whether the library copy in *copy* holds the release's code: each subpackage it has holds
    the release's ``.py`` files, byte for byte."""
    mine = copy / "langslice"
    release = Path(__file__).resolve().parents[1]
    names = [path.name for path in mine.iterdir() if path.is_dir()] if mine.is_dir() else []
    return _sources(mine, names) == _sources(release, names)


def _sources(package: Path, names: Iterable[str]) -> dict[str, bytes]:
    return {
        path.relative_to(package).as_posix(): path.read_bytes()
        for name in names
        for path in (package / name).rglob("*.py")
    }


def module_command(module: str, *arguments: str) -> list[str]:
    """The command that runs *module* (``python -m``) with this process's Python."""
    return [sys.executable, "-m", module, *arguments]


def child_environment(
    extra: Mapping[str, str] | None = None, without: Iterable[str] = ()
) -> dict[str, str]:
    """This process's environment for a LangSlice child, its LangSlice first on ``PYTHONPATH``,
    with *extra* and without the variables *without* names.

    Otherwise a caller running a newer source than its Python has installed would start a child
    that imports the older one. An installed LangSlice is left off."""
    root = Path(__file__).resolve().parents[2]
    dropped = set(without)
    environment = {
        name: value
        for name, value in {**os.environ, **(extra or {})}.items()
        if name not in dropped
    }
    if root.name == "site-packages":
        return environment
    given = [path for path in environment.get("PYTHONPATH", "").split(os.pathsep) if path]
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([str(root), *given]))
    return environment


def start_detached(
    command: Sequence[str], log: Path, without: Iterable[str] = ()
) -> subprocess.Popen[bytes]:
    """Start *command* as a process that outlives this one: no stdin, output appended to *log*,
    the environment :func:`child_environment` without the variables *without* names."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out:
        return subprocess.Popen(
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=child_environment(without=without),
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
    """Whether the process *pid* runs on this machine; one not this user's counts as running."""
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
