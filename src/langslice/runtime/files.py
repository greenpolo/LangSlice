"""Files another process may hold open: replaced, locked and removed again,
and the records of work other processes read."""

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
    """Run *operation* (no arguments), again after a ``PermissionError`` for up to
    :data:`RETRY_S`."""
    deadline = time.monotonic() + RETRY_S
    while True:
        try:
            return operation()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(RETRY_POLL_S)


def replace_file(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """Rename *source* over *target*, retried while another process has it."""
    retried(functools.partial(os.replace, source, target))


@contextlib.contextmanager
def atomic_file(
    path: str | os.PathLike[str], mode: str = "wb", *, permissions: int = 0o644
) -> Iterator[IO[Any]]:
    """Write *path* through a uniquely named temporary file and a rename.

    Two writers never share a temporary and a reader never sees half a file. The file is replaced
    when the block ends without an error and removed when it ends with one. *mode* is ``"wb"`` or
    ``"w"`` (UTF-8, LF); the folder is made when missing. Yields the open temporary file.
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
    """Write *data* as JSON to *path* (:func:`atomic_file`); ``allow_nan=False`` refuses NaN.

    Compact JSON is encoded whole with ``json.dumps``, which runs the C encoder (``json.dump``
    streams through the pure-Python one, several times slower on a large document).
    """
    with atomic_file(path, "w", permissions=permissions) as handle:
        if indent is None:
            handle.write(json.dumps(data, separators=(",", ":"), allow_nan=allow_nan))
        else:
            json.dump(data, handle, indent=indent, allow_nan=allow_nan)


def remove_tree(path: str | os.PathLike[str]) -> None:
    """Delete the folder *path* and everything in it, retrying files another process holds."""
    shutil.rmtree(path, onerror=_remove_again)


def _remove_again(
    function: Callable[[str], object],
    path: str,
    error: tuple[type[BaseException], BaseException, object],
) -> None:
    """Make *path* writable and call *function* on it again."""
    if not isinstance(error[1], PermissionError):
        raise error[1]
    target = Path(path)
    if not target.is_symlink():
        target.chmod(target.stat().st_mode | stat.S_IWRITE)
    retried(functools.partial(function, path))


@dataclass(frozen=True)
class Records:
    """The records of one kind of work: one JSON file per piece in *folder*, written whole.

    Each record names the process that does the work under ``pid``."""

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


@contextlib.contextmanager
def scratch_folder(prefix: str, folder: str | os.PathLike[str] | None = None) -> Iterator[Path]:
    """A new empty folder in *folder* (the system's temporary folder by default), removed with
    what it holds when the block ends. Unlike ``tempfile.TemporaryDirectory`` it is made with
    the permissions its parent passes on: on Windows ``mkdtemp``'s owner-only access list
    shuts out a process the agent's sandbox runs with a restricted token, and an engine
    writing there fails with "Access is denied"."""
    import uuid

    parent = Path(tempfile.gettempdir() if folder is None else folder)
    while True:
        made = parent / f"{prefix}{uuid.uuid4().hex[:12]}"
        try:
            made.mkdir(parents=True)
            break
        except FileExistsError:
            continue
    try:
        yield made
    finally:
        with contextlib.suppress(OSError):
            remove_tree(made)
