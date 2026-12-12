"""The LangSlice windows open on this computer, and opening one for a job.

Each ``langslice gui`` process writes ``~/.langslice/windows/<pid>.json``
(its address and the job folders it was opened on) while it serves, and
removes it when it ends. :func:`show` opens a window on a job unless a live
one was already opened on it, so the main session of a coding agent app can
put the run in front of the user each time it launches a registration agent
without stacking windows.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from langslice.job.folder.layout import LOGS_DIR
from langslice.job.transcripts import folder_key
from langslice.runtime.processes import module_command, process_alive, start_detached

WINDOWS_DIR = "windows"
GUI_LOG = "gui.log"
WINDOW_ENV = "LANGSLICE_WINDOW"
OFF = "off"


def windows_dir() -> Path:
    """The folder of the open windows' files (``~/.langslice/windows``)."""
    return Path.home() / ".langslice" / WINDOWS_DIR


@contextmanager
def registered(url: str, folders: Sequence[Path]) -> Iterator[None]:
    """Record this process's window while the block runs.

    Parameters
    ----------
    url
        The address the window serves.
    folders
        The job folders it was opened on.
    """
    path = windows_dir() / f"{os.getpid()}.json"
    record = {"pid": os.getpid(), "url": url, "folders": [str(f) for f in folders]}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
    except OSError:
        pass
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def showing(job_folder: Path) -> bool:
    """Tell whether a live window was opened on a job.

    Parameters
    ----------
    job_folder
        The job folder.

    Returns
    -------
    bool
        True when a window process that is still running names it.
    """
    wanted = folder_key(str(job_folder))
    try:
        files = list(windows_dir().glob("*.json"))
    except OSError:
        return False
    for path in files:
        try:
            record = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        folders = cast("list[object]", record.get("folders") or [])
        if not process_alive(record.get("pid")):
            path.unlink(missing_ok=True)
        elif any(folder_key(str(folder)) == wanted for folder in folders):
            return True
    return False


def show(job_folder: Path) -> bool:
    """Open a window on a job in a process of its own, unless one is open.

    Parameters
    ----------
    job_folder
        The job folder.

    Returns
    -------
    bool
        True when a window was started; False when one was already open on
        the job, ``LANGSLICE_WINDOW`` is ``off``, or it could not be started
        (said in ``logs/gui.log``).
    """
    if os.environ.get(WINDOW_ENV, "").strip().lower() == OFF or showing(job_folder):
        return False
    try:
        start_detached(
            module_command("langslice", "gui", str(job_folder)),
            job_folder / LOGS_DIR / GUI_LOG,
        )
    except OSError:
        return False
    return True
