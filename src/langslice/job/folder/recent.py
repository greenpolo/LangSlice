"""The jobs and projects opened on this computer, newest last.

Jobs are in ``~/.langslice/recent_jobs.jsonl``, projects in
``~/.langslice/recent_projects.jsonl`` (:func:`remember_project`, one line per
project made or opened: ``folder``, ``at``; ``LANGSLICE_RECENT_PROJECTS``
names another file or ``off``), so the LangSlice window lists the projects
the person or their agent made.

:meth:`langslice.job.job.Job.open` appends one line per open (``folder``,
``image_folder``, ``atlas``, ``at``), so a viewer such as the LangSlice GUI
can list the jobs any door made or resumed. ``LANGSLICE_RECENT_JOBS``
(:data:`RECENT_ENV`) names another file, or ``off`` (also ``0``, ``false``,
``no``, ``none``, empty) for none; the test suite sets it off. Past
:data:`KEEP_BYTES` the file is rewritten with the newest line of each job
folder, the newest :data:`KEEP_JOBS` of them. Writing it never fails an open.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langslice.runtime.files import atomic_file

logger = logging.getLogger(__name__)

RECENT_ENV = "LANGSLICE_RECENT_JOBS"
RECENT_FILE = "recent_jobs.jsonl"
RECENT_PROJECTS_ENV = "LANGSLICE_RECENT_PROJECTS"
RECENT_PROJECTS_FILE = "recent_projects.jsonl"
KEEP_BYTES = 256 * 1024
KEEP_JOBS = 500
_OFF = frozenset({"", "0", "off", "false", "no", "none"})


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
    record = {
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
    record = {
        "folder": os.path.abspath(os.fspath(folder)),
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _append(path, record)


def _append(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record) + "\n")
        if path.stat().st_size > KEEP_BYTES:
            _compact(path)
    except OSError:
        logger.warning("Could not add %s to %s", record["folder"], path, exc_info=True)


def read(path: Path | None = None) -> list[dict[str, Any]]:
    """The list's lines, oldest first; a line that does not parse is skipped."""
    path = path if path is not None else recent_file()
    if path is None:
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("folder"), str):
            out.append(entry)
    return out


def _compact(path: Path) -> None:
    """Rewrite *path* with the newest line of each of the newest
    :data:`KEEP_JOBS` folders, oldest first."""
    newest: dict[str, dict[str, Any]] = {}
    for entry in read(path):
        newest.pop(entry["folder"], None)
        newest[entry["folder"]] = entry
    kept = list(newest.values())[-KEEP_JOBS:]
    with atomic_file(path, "w") as handle:
        handle.writelines(json.dumps(entry) + "\n" for entry in kept)
