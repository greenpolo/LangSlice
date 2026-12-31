"""The jobs and projects opened on this computer, newest last."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, TypedDict

from langslice.runtime.files import atomic_file

logger = logging.getLogger(__name__)

RECENT_ENV = "LANGSLICE_RECENT_JOBS"
RECENT_FILE = "recent_jobs.jsonl"
RECENT_PROJECTS_ENV = "LANGSLICE_RECENT_PROJECTS"
RECENT_PROJECTS_FILE = "recent_projects.jsonl"
KEEP_BYTES = 256 * 1024
KEEP_JOBS = 500
_OFF = frozenset({"", "0", "off", "false", "no", "none"})


class RecentEntry(TypedDict):
    """One line of a list: the folder (absolute), when it was opened (ISO time) and, for a job,
    its image folder and atlas."""

    folder: str
    at: str
    image_folder: NotRequired[str | None]
    atlas: NotRequired[str | None]


def _list_file(env: str, name: str) -> Path | None:
    value = os.environ.get(env)
    if value is None:
        return Path.home() / ".langslice" / name
    if value.strip().lower() in _OFF:
        return None
    return Path(value).expanduser()


def recent_file() -> Path | None:
    """The jobs list's file, or None when it is off."""
    return _list_file(RECENT_ENV, RECENT_FILE)


def recent_projects_file() -> Path | None:
    """The projects list's file, or None when it is off."""
    return _list_file(RECENT_PROJECTS_ENV, RECENT_PROJECTS_FILE)


def remember(
    folder: str | os.PathLike[str], image_folder: str | os.PathLike[str] | None, atlas: str | None
) -> None:
    """Append the job *folder* to the list (absolute paths, an ISO time)."""
    path = recent_file()
    if path is None:
        return
    record: RecentEntry = {
        "folder": os.path.abspath(os.fspath(folder)),
        "image_folder": (
            os.path.abspath(os.fspath(image_folder)) if image_folder is not None else None
        ),
        "atlas": atlas,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _append(path, record)


def remember_project(folder: str | os.PathLike[str]) -> None:
    """Append the project *folder* to the projects list (an absolute path, an ISO time)."""
    path = recent_projects_file()
    if path is None:
        return
    record: RecentEntry = {
        "folder": os.path.abspath(os.fspath(folder)),
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _append(path, record)


def _append(path: Path, record: RecentEntry) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record) + "\n")
        if path.stat().st_size > KEEP_BYTES:
            _compact(path)
    except OSError:
        logger.warning("Could not add %s to %s", record["folder"], path, exc_info=True)


def read(path: Path | None = None) -> list[RecentEntry]:
    """The list's lines, oldest first; a line that does not parse is skipped."""
    path = path if path is not None else recent_file()
    if path is None:
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    out: list[RecentEntry] = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("folder"), str):
            held = RecentEntry(folder=entry["folder"], at=str(entry.get("at", "")))
            for key in ("image_folder", "atlas"):
                value = entry.get(key)
                if key in entry and (value is None or isinstance(value, str)):
                    held[key] = value
            out.append(held)
    return out


def _compact(path: Path) -> None:
    """Rewrite *path* with the newest line of each of the newest :data:`KEEP_JOBS` folders."""
    newest: dict[str, RecentEntry] = {}
    for entry in read(path):
        newest.pop(entry["folder"], None)
        newest[entry["folder"]] = entry
    kept = list(newest.values())[-KEEP_JOBS:]
    with atomic_file(path, "w") as handle:
        handle.writelines(json.dumps(entry) + "\n" for entry in kept)
