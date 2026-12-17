"""What the window tells the agent about where the person is: the window file.

The page reports what it shows (``POST view``) each time the person goes somewhere else; the
server writes it as a :class:`~langslice.job.folder.window.WindowView`, with the folders its own
lists give for the project and job indexes the page names, so the agent reads the same picture
(``langslice window``, ``langslice project FOLDER show``).
"""

from __future__ import annotations

import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from langslice.gui import labels
from langslice.gui.watch.jobs import JobList
from langslice.gui.watch.projects import ProjectList
from langslice.job.folder.window import WindowView, read_view, window_file, write_view

PAGES = ("projects", "setup", "run", "review", "jobs")
MAX_SHOWN = 12
MAX_TEXT = 260


class ViewError(ValueError):
    """A report of what the window shows that cannot be kept."""


def _text(fields: dict[str, object], key: str) -> str:
    value = fields.get(key)
    return value[:MAX_TEXT] if isinstance(value, str) else ""


def _texts(fields: dict[str, object], key: str) -> list[str]:
    value = fields.get(key)
    if not isinstance(value, list):
        return []
    return [item[:MAX_TEXT] for item in value if isinstance(item, str)]


def _index(fields: dict[str, object], key: str) -> int | None:
    value = fields.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def says(view: WindowView) -> str:
    """*view* in a few plain words: ``On the Agents step of Exp12. Brain F38 is open.``"""
    of = f" of {view.name}" if view.name else ""
    if view.page == "projects":
        return "On the Projects page."
    if view.page == "setup":
        step = labels.STEP_LABELS.get(view.step, view.step)
        words = [f"On the {step} step{of}."]
        if view.brain:
            words.append(f"Brain {view.brain} is open.")
    elif view.page == "review":
        words = [f"Reviewing the registration{of}."]
        if view.brain:
            words.append(f"Brain {view.brain} is shown.")
    else:
        words = [f"Watching the run{of}." if view.page == "run" else "Watching a job."]
        if view.brain:
            words.append(f"Brain {view.brain} is shown.")
    if view.section:
        words.append(f"Looking at {view.section}.")
    elif view.shown:
        words.append(f"On screen: {', '.join(view.shown)}.")
    return " ".join(words)


class Looking:
    """The window file of one ``langslice gui`` process, written as its page reports."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else window_file()
        self.lock = threading.Lock()
        self.view: WindowView | None = None

    def report(self, request: object, projects: ProjectList, jobs: JobList) -> WindowView:
        """Keep what the page shows (``page``, ``step``, ``project`` and ``job`` as the indexes
        of this window's lists, ``brain``, ``section``, ``shown``); the view as written.
        ``ViewError`` for a page the window does not have."""
        fields = {str(k): v for k, v in request.items()} if isinstance(request, dict) else {}
        page = _text(fields, "page")
        if page not in PAGES:
            raise ViewError(f"The window has no page {page!r}.")
        project_index = _index(fields, "project")
        watch = projects.get(project_index) if project_index is not None else None
        held_project = (
            watch.read() if watch is not None and page in ("setup", "run", "review") else None
        )
        job_index = _index(fields, "job")
        shows_job = job_index is not None and page in ("run", "review", "jobs")
        watcher = jobs.get(job_index) if shows_job and job_index is not None else None
        looking = page in ("setup", "run", "review", "jobs")
        step = _text(fields, "step") if page == "setup" else ""
        made = WindowView(
            open=True,
            pid=os.getpid(),
            at=datetime.now(UTC).isoformat(timespec="seconds"),
            page=page,
            step=step if step in labels.STEP_LABELS else "",
            project=str(watch.folder) if watch is not None and held_project is not None else "",
            name=held_project.name if held_project is not None else "",
            job=str(watcher.folder) if watcher is not None else "",
            brain=_text(fields, "brain") if looking else "",
            section=_text(fields, "section") if looking else "",
            shown=_texts(fields, "shown")[:MAX_SHOWN] if page in ("run", "review", "jobs") else [],
        )
        made = made.model_copy(update={"says": says(made)})
        with self.lock:
            held = self.view
            if held is not None and held.model_copy(update={"at": made.at}) == made:
                return held
            self.view = made
            write_view(made, self.path)
        return made

    def close(self) -> None:
        """Mark the window file closed, when this process wrote it last."""
        with self.lock:
            held = self.view
            if held is None:
                return
            written = read_view(self.path)
            if written is not None and written.pid == os.getpid():
                write_view(held.model_copy(update={"open": False}), self.path)
