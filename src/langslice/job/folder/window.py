"""What the LangSlice window shows, in a file the agent reads (``~/.langslice/window.json``).

The window writes it whenever the person goes somewhere else in it; ``langslice window`` and
``langslice project FOLDER show`` read it. ``LANGSLICE_WINDOW`` names another file, or ``off``.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from langslice.job.folder.recent import home_file
from langslice.runtime.files import write_json_atomic
from langslice.runtime.processes import process_alive

logger = logging.getLogger(__name__)


class WindowView(BaseModel):
    """The window's view of itself: ``open`` while its process lives, ``at`` when the person
    last moved (UTC, ISO 8601), the ``page`` (``projects``, ``setup``, ``run``, ``review`` or
    ``jobs``) and Setup ``step``, the ``project``, ``job`` and ``brain`` folders, the picked
    ``section``, the sections ``shown``, and all of it as a sentence (``says``)."""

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
    shown: list[str] = Field(default_factory=list[str])
    says: str = ""


def window_file() -> Path | None:
    """The window file, or None when it is off."""
    return home_file("LANGSLICE_WINDOW", "window.json")


def write_view(view: WindowView, path: Path | None = None) -> None:
    """Write *view* to the window file (or *path*); nothing when the file is off."""
    target = path if path is not None else window_file()
    try:
        if target is not None:
            write_json_atomic(target, view.model_dump(mode="json"))
    except OSError:
        logger.warning("Could not write %s", target, exc_info=True)


def read_view(path: Path | None = None) -> WindowView | None:
    """The window file as written; None when it is off, missing or not a window file."""
    target = path if path is not None else window_file()
    try:
        return None if target is None else WindowView.model_validate_json(target.read_text("utf-8"))
    except (OSError, ValidationError):
        return None


def current_view(path: Path | None = None) -> WindowView | None:
    """The window file with ``open`` true only while the process that wrote it lives."""
    view = read_view(path)
    if view is None:
        return None
    return view.model_copy(update={"open": view.open and process_alive(view.pid)})
