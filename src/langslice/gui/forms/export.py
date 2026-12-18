"""The window's Export panel: a job's registration as another program's file.

The formats are the registry's that have a ``group``
(:data:`langslice.job.exports.formats.EXPORTERS`), under the registry's group headings
(:data:`~langslice.job.exports.formats.GROUPS`); this module holds no format."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import langslice
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.refusal import RefusedError
from langslice.job.exports.abba import MAX_POINTS
from langslice.job.exports.exporter import Progress, Written
from langslice.job.exports.formats import EXPORTERS, GROUPS

MIN_LANDMARKS = 100
MENU = frozenset(item.name for item in EXPORTERS if item.group is not None)
STOPPED = "The export stopped on an unexpected error; the window's console has its report."


class ExportError(ValueError):
    """An export request that cannot be started."""


class ExportStatus(StrEnum):
    """Where a job's last export is."""

    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class ExportState:
    """One job's last export, as the page reads it: ``state`` (idle, running, done or failed),
    ``message``, ``skipped`` sections, ``started`` (seconds since the epoch), and while a
    format that writes its sections one by one runs, ``done`` of ``total`` sections."""

    state: ExportStatus = ExportStatus.IDLE
    format: str = ""
    path: str = ""
    message: str = ""
    skipped: int = 0
    started: float = 0.0
    seconds: float = 0.0
    done: int = 0
    total: int = 0


Runner = Callable[[Path, str, int, Progress], Written]


def run_export(folder: Path, kind: str, landmarks: int, progress: Progress) -> Written:
    """Write one export of the job in *folder*, telling *progress* of each section."""
    with langslice.open_job(folder) as handle:
        if kind == "abba":
            return handle.export(kind, progress=progress, landmarks=landmarks)
        return handle.export(kind, progress=progress)


class Exports:
    """Each listed job's last export; *run* writes one (tests pass their own)."""

    def __init__(self, run: Runner = run_export) -> None:
        self._run = run
        self._lock = threading.Lock()
        self._states: dict[Path, ExportState] = {}

    def state(self, folder: Path) -> ExportState:
        """Return the job's last export; idle when nothing was exported in this window."""
        with self._lock:
            return self._states.get(Path(folder), ExportState())

    def start(self, folder: Path, kind: str, *, landmarks: int = MAX_POINTS) -> ExportState:
        """Start an export of *kind* (a name of :data:`MENU`) for the job in *folder*.

        *landmarks* is an ABBA project's most landmark pairs per warp. ``ExportError`` for a format
        the menu does not offer, a landmark count out of range, or an export already running.
        """
        if kind not in MENU:
            raise ExportError(f"LangSlice cannot export {kind!r}")
        if not MIN_LANDMARKS <= landmarks <= MAX_POINTS:
            raise ExportError(f"A warp takes {MIN_LANDMARKS} to {MAX_POINTS} landmarks.")
        folder = Path(folder)
        with self._lock:
            last = self._states.get(folder)
            if last is not None and last.state == ExportStatus.RUNNING:
                raise ExportError("An export of this job is still being written.")
            running = ExportState(state=ExportStatus.RUNNING, format=kind, started=time.time())
            self._states[folder] = running
        threading.Thread(
            target=self._work,
            args=(folder, kind, landmarks),
            daemon=True,
            name=f"langslice-export-{kind}",
        ).start()
        return running

    def _progress(self, folder: Path) -> Progress:
        def heard(done: int, total: int) -> None:
            with self._lock:
                now = self._states[folder]
                self._states[folder] = replace(now, done=done, total=total)

        return heard

    def _work(self, folder: Path, kind: str, landmarks: int) -> None:
        """Write one export and record how it ended. An error no exporter is known to raise
        still ends it as failed (and goes on to the thread's report), so the brain is never
        left "still being written"."""
        started = time.perf_counter()
        done = ExportState(state=ExportStatus.FAILED, format=kind, message=STOPPED)
        try:
            written = self._run(folder, kind, landmarks, self._progress(folder))
            done = ExportState(
                state=ExportStatus.DONE,
                format=kind,
                path=written.path,
                message=written.message,
                skipped=len(written.skipped),
            )
        except RefusedError as refusal:
            done = ExportState(state=ExportStatus.FAILED, format=kind, message=str(refusal))
        except IMAGE_FAILURES as exc:
            message = str(exc) or type(exc).__name__
            done = ExportState(state=ExportStatus.FAILED, format=kind, message=message)
        finally:
            seconds = round(time.perf_counter() - started, 1)
            with self._lock:
                began = self._states[folder].started
                self._states[folder] = replace(done, started=began, seconds=seconds)


def export_menu() -> list[dict[str, object]]:
    """The Export panel's groups (``GET exports``), each with its heading and its formats, in
    the registry's order."""
    return [
        {
            "name": str(group),
            "title": title,
            "formats": [
                {"name": item.name, "label": item.label, "about": item.about, "slow": item.slow}
                for item in EXPORTERS
                if item.group == group
            ],
        }
        for group, title in GROUPS.items()
    ]


def reveal(folder: Path, written: str = "") -> None:
    """Open in the system's file browser the folder of *written* (the path the job's last
    export answered: that folder, or the folder holding that file), else the job's
    ``exports/`` folder (``ExportError`` if neither is there yet)."""
    target = Path(folder) / "exports"
    if written:
        held = Path(written)
        target = held if held.is_dir() else held.parent
    if not target.is_dir():
        raise ExportError("Nothing has been exported from this job yet.")
    if sys.platform == "win32":
        os.startfile(target)
        return
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    subprocess.Popen([opener, str(target)], stdin=subprocess.DEVNULL)
