"""Files another process may hold open: replaced, locked and removed again,
and the records of work other processes read.

On Windows a file another process has open (a reader that takes no lock,
the LangSlice window's watcher, a memory-mapped array, a virus scanner)
cannot be replaced or deleted while that handle lives, and a lock file
being deleted cannot be opened: the call fails with ``PermissionError``
(``WinError 5`` or ``32``). Such handles live for milliseconds, so the
functions here try again for up to :data:`RETRY_S` before the error
stands. Elsewhere the first try is the answer and they cost nothing.

A piece of work that another process may ask about (a background fit, a
detached run of a command) is a JSON record in a folder of its kind
(:class:`Records`), each naming the process that does the work, so any
process tells running work from work whose process is gone.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, TypeVar

Result = TypeVar("Result")

RETRY_S = 1.0
RETRY_POLL_S = 0.02


def retried(operation: Callable[[], Result]) -> Result:
    """Run *operation*, again after a ``PermissionError`` for a while.

    The tries go on for up to :data:`RETRY_S` seconds; the last error is
    raised.

    Parameters
    ----------
    operation
        The call to make, without arguments (a ``functools.partial``).

    Returns
    -------
    Result
        What *operation* returns.
    """
    deadline = time.monotonic() + RETRY_S
    while True:
        try:
            return operation()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(RETRY_POLL_S)


def replace_file(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """Rename *source* over *target*, retried while another process has it.

    Parameters
    ----------
    source
        The finished temporary file.
    target
        The file it replaces, atomically.
    """
    retried(functools.partial(os.replace, source, target))


@contextlib.contextmanager
def atomic_file(
    path: str | os.PathLike[str], mode: str = "wb", *, permissions: int = 0o644
) -> Iterator[IO[Any]]:
    """Write *path* through a uniquely named temporary file in the same
    folder and a rename, so two writers never share a temporary and a reader
    never sees half a file.

    The file is replaced when the block ends without an error and removed
    when it ends with one.

    Parameters
    ----------
    path
        The file to write; its folder is made when missing.
    mode
        ``"wb"`` or ``"w"`` (UTF-8, LF line ends).
    permissions
        The file's permission bits.

    Yields
    ------
    IO
        The open temporary file.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        if "b" in mode:
            handle = os.fdopen(fd, mode)
        else:
            handle = os.fdopen(fd, mode, encoding="utf-8", newline="\n")
        with handle:
            yield handle
        os.chmod(tmp_path, permissions)
        replace_file(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def write_json_atomic(
    path: str | os.PathLike[str],
    data: Any,
    *,
    indent: int | None = 2,
    allow_nan: bool = True,
    permissions: int = 0o644,
) -> None:
    """Write *data* as JSON to *path* (:func:`atomic_file`).

    Parameters
    ----------
    path
        The file to write; its folder is made when missing.
    data
        The JSON-serialisable value.
    indent
        The indent of the text; None writes it compact.
    allow_nan
        False raises ``ValueError`` for a NaN or infinity.
    permissions
        The file's permission bits.
    """
    with atomic_file(path, "w", permissions=permissions) as handle:
        if indent is None:
            json.dump(data, handle, separators=(",", ":"), allow_nan=allow_nan)
        else:
            json.dump(data, handle, indent=indent, allow_nan=allow_nan)


def remove_tree(path: str | os.PathLike[str]) -> None:
    """Delete the folder *path* and everything in it.

    A read-only file is made writable, and a file another process holds
    is tried again.

    Parameters
    ----------
    path
        The folder to delete.
    """
    shutil.rmtree(path, onerror=_remove_again)


def _remove_again(
    function: Callable[[str], object],
    path: str,
    error: tuple[type[BaseException], BaseException, object],
) -> None:
    """Make *path* writable and call *function* on it again.

    ``rmtree``'s error handler; any other failure is raised as it was.
    """
    if not isinstance(error[1], PermissionError):
        raise error[1]
    target = Path(path)
    if not target.is_symlink():
        target.chmod(target.stat().st_mode | stat.S_IWRITE)
    retried(functools.partial(function, path))


@dataclass(frozen=True)
class Records:
    """The records of one kind of work: one JSON file per piece in *folder*,
    written whole (:func:`write_json_atomic`), so a reader in any process
    sees a record as it was last written. Each record names the process that
    does the work under ``pid``."""

    folder: Path

    def path(self, name: str) -> Path:
        """The file of the record *name*."""
        return self.folder / f"{name}.json"

    def write(self, name: str, record: Mapping[str, Any]) -> None:
        """Write the record *name* whole, making the folder when missing."""
        write_json_atomic(self.path(name), dict(record))

    def read(self, name: str) -> dict[str, Any] | None:
        """The record *name*; None when there is none or it cannot be read."""
        try:
            held = json.loads(self.path(name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return held if isinstance(held, dict) else None

    def names(self) -> list[str]:
        """The names of every record in the folder."""
        if not self.folder.is_dir():
            return []
        return [path.stem for path in self.folder.glob("*.json")]

    def all(self) -> list[dict[str, Any]]:
        """Every record that can be read, in no order."""
        return [held for name in self.names() if (held := self.read(name)) is not None]
