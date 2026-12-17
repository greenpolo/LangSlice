"""What the LangSlice window shows, in a file the agent reads (``~/.langslice/window.json``).

The window writes it whenever the person goes somewhere else in it (a page, a step, a brain, a
section); ``langslice window`` and ``langslice project FOLDER show`` read it, so the person and
their agent see one picture. ``LANGSLICE_WINDOW`` names another file, or ``off`` for none.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from langslice.runtime.files import write_json_atomic
from langslice.runtime.processes import process_alive

logger = logging.getLogger(__name__)

WINDOW_ENV = "LANGSLICE_WINDOW"
WINDOW_FILE = "window.json"
_OFF = frozenset({"", "0", "off", "false", "no", "none"})


class WindowView(BaseModel):
    """The window's view of itself.

    ``open`` is true while the window's process lives; ``at`` is when the person last went
    somewhere else (UTC, ISO 8601). ``page`` is ``projects``, ``setup``, ``run``, ``review`` (the
    Review & export tab) or ``jobs`` (a job opened without a project); ``step`` is the Setup step
    (``images``, ``registration``, ``agents`` or ``launch``). ``project`` is the project's
    folder, ``job`` the shown job's folder, ``brain`` the open brain, ``section`` the one the
    person picked and ``shown`` the sections on screen. ``says`` is all of it as a sentence.
    """

    open: bool = False
    pid: int = 0
    at: str = ""
    page: str = ""
    step: str = ""
    project: str = ""
    name: str = ""
    job: str = ""
    brain: str = ""
    section: str = ""
    shown: list[str] = Field(default_factory=list)
    says: str = ""


def window_file() -> Path | None:
    """The window file, or None when it is off."""
    value = os.environ.get(WINDOW_ENV)
    if value is None:
        return Path.home() / ".langslice" / WINDOW_FILE
    if value.strip().lower() in _OFF:
        return None
    return Path(value).expanduser()


def write_view(view: WindowView, path: Path | None = None) -> None:
    """Write *view* to the window file (or *path*); nothing when the file is off."""
    target = path if path is not None else window_file()
    if target is None:
        return
    try:
        write_json_atomic(target, view.model_dump(mode="json"))
    except OSError:
        logger.warning("Could not write %s", target, exc_info=True)


def read_view(path: Path | None = None) -> WindowView | None:
    """The window file as written; None when it is off, missing or not a window file."""
    target = path if path is not None else window_file()
    if target is None:
        return None
    try:
        return WindowView.model_validate_json(target.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None


def current_view(path: Path | None = None) -> WindowView | None:
    """The window file with ``open`` true only while the process that wrote it lives."""
    view = read_view(path)
    if view is None:
        return None
    return view.model_copy(update={"open": view.open and process_alive(view.pid)})


def on_project(view: WindowView, folder: str | os.PathLike[str]) -> bool:
    """Whether *view* shows the project in *folder*."""
    if not view.project:
        return False
    return os.path.normcase(os.path.realpath(view.project)) == os.path.normcase(
        os.path.realpath(folder)
    )
