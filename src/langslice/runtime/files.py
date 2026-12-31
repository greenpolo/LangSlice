"""Files another process may hold open: replaced, locked and removed again."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Literal, TypeAlias, TypeVar

Result = TypeVar("Result")

RETRY_S = 1.0
RETRY_POLL_S = 0.02
FILE_PERMISSIONS = 0o644

Json: TypeAlias = None | bool | int | float | str | Sequence["Json"] | Mapping[str, "Json"]


def retried(operation: Callable[[], Result]) -> Result:
    """Run *operation*, again after a ``PermissionError`` (another process holds the file) for
    up to :data:`RETRY_S`."""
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
    path: str | os.PathLike[str], mode: Literal["wb", "w"] = "wb"
) -> Generator[IO[Any], None, None]:
    """Write *path* through a temporary file of its own and a rename, so a reader never sees half
    a file; the file is left as it was when the block raises. ``"w"`` writes UTF-8 with LF."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        encoding, newline = (None, None) if mode == "wb" else ("utf-8", "\n")
        with os.fdopen(fd, mode, encoding=encoding, newline=newline) as handle:
            yield handle
        os.chmod(tmp_path, FILE_PERMISSIONS)
        replace_file(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def write_json_atomic(path: str | os.PathLike[str], data: Json, *, indent: int | None = 2) -> None:
    """Write *data* as JSON to *path* (:func:`atomic_file`); compact when *indent* is None,
    encoded whole by the C encoder."""
    with atomic_file(path, "w") as handle:
        if indent is None:
            handle.write(json.dumps(data, separators=(",", ":")))
        else:
            json.dump(data, handle, indent=indent)


def remove_tree(path: str | os.PathLike[str]) -> None:
    """Delete the folder *path* and everything in it, retrying files another process holds."""

    def again(function: Callable[[str], object], name: str, error: BaseException) -> None:
        if not isinstance(error, PermissionError):
            raise error
        target = Path(name)
        if not target.is_symlink():
            target.chmod(target.stat().st_mode | stat.S_IWRITE)
        retried(functools.partial(function, name))

    shutil.rmtree(path, onerror=lambda function, name, info: again(function, name, info[1]))


@contextlib.contextmanager
def scratch_folder(
    prefix: str, folder: str | os.PathLike[str] | None = None
) -> Generator[Path, None, None]:
    """A new empty folder in *folder* (the system's temporary folder by default), removed when
    the block ends. Unlike ``mkdtemp`` it takes its parent's permissions, which a Windows sandbox
    with a restricted token needs to write there."""
    parent = Path(tempfile.gettempdir() if folder is None else folder)
    made = parent / f"{prefix}{uuid.uuid4().hex[:12]}"
    made.mkdir(parents=True)
    try:
        yield made
    finally:
        with contextlib.suppress(OSError):
            remove_tree(made)
