"""The jobs and projects opened on this computer, newest last (one JSON line each)."""

from __future__ import annotations

import contextlib
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from langslice.runtime.files import atomic_file

logger = logging.getLogger(__name__)

RECENT_ENV = "LANGSLICE_RECENT_JOBS"
RECENT_PROJECTS_ENV = "LANGSLICE_RECENT_PROJECTS"
KEEP_BYTES = 256 * 1024
KEEP_JOBS = 500
_OFF = frozenset({"", "0", "off", "false", "no", "none"})


class RecentEntry(TypedDict):
    """One line: the folder (absolute), when it was opened (ISO time) and, for a job, its image
    folder and atlas."""

    folder: str
    at: str
    image_folder: NotRequired[str | None]
    atlas: NotRequired[str | None]


ENTRY: TypeAdapter[RecentEntry] = TypeAdapter(RecentEntry)


def home_file(env: str, name: str) -> Path | None:
    """``~/.langslice/<name>``, or the file the variable *env* names; None when it says off."""
    value = os.environ.get(env)
    if value is None:
        return Path.home() / ".langslice" / name
    return None if value.strip().lower() in _OFF else Path(value).expanduser()


def recent_file() -> Path | None:
    """The jobs list's file, or None when it is off."""
    return home_file(RECENT_ENV, "recent_jobs.jsonl")


def recent_projects_file() -> Path | None:
    """The projects list's file, or None when it is off."""
    return home_file(RECENT_PROJECTS_ENV, "recent_projects.jsonl")


def remember(folder: Path, image_folder: Path | None, atlas: str) -> None:
    """Append the job *folder* to the jobs list."""
    images = None if image_folder is None else _absolute(image_folder)
    _append(recent_file(), {**_entry(folder), "image_folder": images, "atlas": atlas})


def remember_project(folder: str | os.PathLike[str]) -> None:
    """Append the project *folder* to the projects list."""
    _append(recent_projects_file(), _entry(folder))


def _absolute(path: str | os.PathLike[str]) -> str:
    return os.path.normpath(Path(path).absolute())


def _entry(folder: str | os.PathLike[str]) -> RecentEntry:
    return {"folder": _absolute(folder), "at": datetime.now(UTC).isoformat(timespec="seconds")}


def _append(path: Path | None, record: RecentEntry) -> None:
    """Append *record*, keeping each folder's newest line once the file passes
    :data:`KEEP_BYTES`."""
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record) + "\n")
        if path.stat().st_size > KEEP_BYTES:
            _keep_newest(path)
    except OSError:
        logger.warning("Could not add %s to %s", record["folder"], path, exc_info=True)


def _keep_newest(path: Path) -> None:
    newest: dict[str, RecentEntry] = {}
    for entry in read(path):
        newest.pop(entry["folder"], None)
        newest[entry["folder"]] = entry
    with atomic_file(path, "w") as handle:
        handle.writelines(json.dumps(entry) + "\n" for entry in list(newest.values())[-KEEP_JOBS:])


def read(path: Path | None = None) -> list[RecentEntry]:
    """The list's lines, oldest first; a line that does not parse is skipped."""
    path = path if path is not None else recent_file()
    try:
        lines = [] if path is None else path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[RecentEntry] = []
    for line in lines:
        with contextlib.suppress(ValidationError):
            out.append(ENTRY.validate_json(line))
    return out
