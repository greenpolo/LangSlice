"""Watching project files: what the window's project pages show.

A project (:mod:`langslice.job.project`) is one file, ``langslice-project.json``,
which the window and the person's main agent both edit. :class:`ProjectWatch`
rereads it when its size or modification time changes and keeps a version that
moves on every change, so the page asks for the project again only when it
moved. A change the window did not write itself (the main agent's, through
``langslice project ...``) is kept for :data:`MARK_S` as :class:`Mark` rows, so
the page can show what the agent changed. The view also carries the pixel size
the image files' own tags give (:class:`DetectedSize`), so a size no one typed
shows as the run will read it. :class:`ProjectList` is the set of
projects one window serves: the folders it was given and the projects
``~/.langslice/recent_projects.jsonl`` names.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langslice.core.sections.reading import read_pixel_size_um
from langslice.gui.watch.jobs import JobList, JobWatcher
from langslice.job.folder.layout import JOB_FILE
from langslice.job.folder.recent import read, remember_project
from langslice.job.project import (
    PROJECT_SETTINGS,
    Project,
    StaleProject,
    brain_folder,
    new_project,
    problems,
    project_file,
    read_project,
    section_ids,
    unassigned,
    write_project,
)

MARK_S = 8.0
MAX_RECENT = 40
WRITE_TRIES = 3
SIZE_DIGITS = 4


@dataclass(frozen=True)
class DetectedSize:
    """The pixel size the image files' own tags give
    (:func:`langslice.core.sections.reading.read_pixel_size_um`), as the run
    reads it when no one typed one: ``pixel_size_um`` when every tagged file
    says the same size (to :data:`SIZE_DIGITS` significant digits), else None;
    ``tagged`` of ``files`` files say one, and ``sizes`` different sizes.
    """

    pixel_size_um: float | None
    tagged: int
    files: int
    sizes: int


class FileSizes:
    """Each image file's tagged pixel size, read once per version of the file."""

    def __init__(self) -> None:
        self._held: dict[str, tuple[tuple[int, int], float | None]] = {}

    def of(self, path: str) -> float | None:
        try:
            info = os.stat(path)
        except OSError:
            return None
        stamp = (info.st_size, info.st_mtime_ns)
        held = self._held.get(path)
        if held is None or held[0] != stamp:
            size = read_pixel_size_um(path)
            held = (stamp, None if size is None else float(f"{size:.{SIZE_DIGITS}g}"))
            self._held[path] = held
        return held[1]

    def detect(self, paths: list[str]) -> DetectedSize:
        """What *paths* say together (see :class:`DetectedSize`)."""
        found = [size for size in map(self.of, paths) if size is not None]
        sizes = sorted(set(found))
        return DetectedSize(
            sizes[0] if len(sizes) == 1 else None, len(found), len(paths), len(sizes)
        )


@dataclass(frozen=True)
class Mark:
    """One thing the main agent changed in the project, seen at *at* (epoch seconds).

    ``kind`` is ``project`` (a project setting, ``name`` the setting), ``brain``
    (a brain made or given images, ``images`` the new ones), ``order`` (a brain's
    images reordered), ``facts`` (a brain's facts), ``removed`` (a brain
    dropped), ``agent`` (an agent made or changed) or ``removed-agent``.
    """

    kind: str
    name: str
    at: float
    images: list[str] = field(default_factory=list)


def changes(old: Project, new: Project, at: float) -> list[Mark]:
    """What changed from *old* to *new*, as marks seen at *at*."""
    marks = [
        Mark("project", name, at)
        for name in PROJECT_SETTINGS
        if getattr(old, name) != getattr(new, name)
    ]
    for name, brain in new.brains.items():
        held = old.brains.get(name)
        if held is None:
            marks.append(Mark("brain", name, at, list(brain.images)))
            continue
        before = set(held.images)
        added = [path for path in brain.images if path not in before]
        if added:
            marks.append(Mark("brain", name, at, added))
        elif brain.images != held.images:
            marks.append(Mark("order", name, at))
        if brain.model_copy(update={"images": []}) != held.model_copy(update={"images": []}):
            marks.append(Mark("facts", name, at))
    marks += [Mark("removed", name, at) for name in old.brains if name not in new.brains]
    marks += [
        Mark("agent", name, at)
        for name, agent in new.agents.items()
        if old.agents.get(name) != agent
    ]
    marks += [Mark("removed-agent", name, at) for name in old.agents if name not in new.agents]
    return marks


class ProjectWatch:
    """One project folder's file, reread when it changes (see the module text)."""

    def __init__(self, folder: Path, clock: Callable[[], float] = time.time) -> None:
        self.folder = folder
        self.clock = clock
        self.lock = threading.Lock()
        self.version = 0
        self.project: Project | None = None
        self.error = ""
        self.marks: list[Mark] = []
        self._stamp: tuple[int, int] | None = None
        self._mine: Project | None = None
        self._file_sizes = FileSizes()

    def read(self) -> Project | None:
        """The project as its file now holds it (None when it cannot be read)."""
        with self.lock:
            self._reread()
            return self.project

    def _reread(self, *, force: bool = False) -> None:
        path = project_file(self.folder)
        try:
            info = path.stat()
        except OSError:
            if self._stamp is not None or not self.error:
                self._stamp = None
                self.project = None
                self.error = f"{path} is missing."
                self.version += 1
            return
        stamp = (info.st_size, info.st_mtime_ns)
        if stamp == self._stamp and not force:
            return
        self._stamp = stamp
        try:
            project = read_project(self.folder)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
            self.version += 1
            return
        if project == self.project:
            if self.error:
                self.error = ""
                self.version += 1
            return
        if self.project is not None and project != self._mine:
            now = self.clock()
            self.marks = [m for m in self.marks if now - m.at < MARK_S]
            self.marks += changes(self.project, project, now)
        self.project = project
        self.error = ""
        self.version += 1

    def write(self, edit: Callable[[Project], Project]) -> Project:
        """Apply *edit* to the project as its file holds it now and write the
        result; the change is the window's own, so it is not marked. When the
        main agent wrote the file in between (:class:`StaleProject`), the
        edit is applied again to what it wrote, up to :data:`WRITE_TRIES` times.

        Raises
        ------
        FileNotFoundError
            When the folder holds no project file.
        ValueError
            When the file cannot be read, *edit* refuses, or the file kept
            changing.
        """
        with self.lock:
            for _ in range(WRITE_TRIES):
                self._reread(force=True)
                if self.project is None:
                    raise FileNotFoundError(self.error or f"{self.folder} holds no project")
                try:
                    written = write_project(self.folder, edit(self.project))
                except StaleProject:
                    continue
                self._mine = written
                self._reread(force=True)
                return written
            raise StaleProject(f"{project_file(self.folder)} kept changing; try again.")

    def view(self) -> dict[str, Any]:
        """The page's view of the project (the ``projects/<n>`` answer)."""
        with self.lock:
            self._reread()
            now = self.clock()
            self.marks = [m for m in self.marks if now - m.at < MARK_S]
            project = self.project
            base: dict[str, Any] = {
                "version": self.version,
                "folder": str(self.folder),
                "error": self.error,
                "marks": [asdict(m) for m in self.marks],
                "now": now,
            }
        if project is None:
            return {**base, "project": None}
        return {
            **base,
            "project": project.model_dump(mode="json"),
            "problems": problems(project),
            "unassigned": unassigned(project),
            "sections": {
                name: [
                    {"path": path, "section": section, "exists": os.path.isfile(path)}
                    for section, path in section_ids(brain).items()
                ]
                for name, brain in project.brains.items()
            },
            "handoff": handoff(self.folder),
            "detected": {
                "all": asdict(
                    self._file_sizes.detect(
                        [path for brain in project.brains.values() for path in brain.images]
                    )
                ),
                "brains": {
                    name: asdict(self._file_sizes.detect(list(brain.images)))
                    for name, brain in project.brains.items()
                },
            },
        }

    def brain_jobs(self, jobs: JobList) -> dict[str, tuple[int, JobWatcher]]:
        """The brains whose registration has begun, each with its job's index in
        *jobs* (added there when new) and its watcher."""
        project = self.read()
        if project is None:
            return {}
        found: dict[str, tuple[int, JobWatcher]] = {}
        for name in project.brains:
            folder = brain_folder(self.folder, name)
            if (folder / JOB_FILE).is_file():
                index, watcher = jobs.add(folder)
                watcher.peek()
                found[name] = (index, watcher)
        return found


def handoff(folder: Path) -> str:
    """The line a person pastes into their agent app to start the project's run."""
    return f'Read my LangSlice project at "{folder}" and start its run.'


def run_state(words: list[str], brains: int) -> str:
    """A project's or an agent's state from its brains' status words (*brains*
    in all): ``Setting up`` before any registration began, ``Running`` while one
    runs, ``Finished`` once every brain was submitted, else ``Waiting``."""
    if not words:
        return "Setting up"
    if "Running" in words:
        return "Running"
    if len(words) == brains and all(word == "Submitted" for word in words):
        return "Finished"
    return "Waiting"


class ProjectList:
    """The projects one window serves: the folders it was given (first) and the
    recent projects file's (*recent*, None for none), newest first."""

    def __init__(self, folders: list[Path] | None = None, *, recent: Path | None = None) -> None:
        self.recent = recent
        self.lock = threading.Lock()
        self.watches: list[ProjectWatch] = []
        self._index: dict[Path, int] = {}
        self._recent_stamp: tuple[int, int] | None = None
        for folder in folders or []:
            self._add(Path(os.path.abspath(folder)))

    def _add(self, folder: Path) -> int:
        known = self._index.get(folder)
        if known is not None:
            return known
        self._index[folder] = len(self.watches)
        self.watches.append(ProjectWatch(folder))
        return self._index[folder]

    def refresh(self) -> None:
        """Add the projects the recent projects file names that are not listed yet."""
        if self.recent is None:
            return
        try:
            info = self.recent.stat()
        except OSError:
            return
        stamp = (info.st_size, info.st_mtime_ns)
        if stamp == self._recent_stamp:
            return
        self._recent_stamp = stamp
        seen: list[Path] = []
        for entry in reversed(read(self.recent)):
            path = Path(os.path.abspath(entry["folder"]))
            if path not in seen and project_file(path).is_file():
                seen.append(path)
            if len(seen) >= MAX_RECENT:
                break
        with self.lock:
            for path in reversed(seen):
                self._add(path)

    def get(self, index: int) -> ProjectWatch | None:
        with self.lock:
            return self.watches[index] if 0 <= index < len(self.watches) else None

    def open(self, folder: str) -> int:
        """List the project in *folder* and remember it; its index.

        Raises
        ------
        FileNotFoundError
            When the folder holds no project.
        ValueError
            When its file is not a project this LangSlice reads.
        """
        where = Path(os.path.abspath(os.path.expanduser(folder)))
        read_project(where)
        remember_project(where)
        with self.lock:
            return self._add(where)

    def new(self, folder: str, name: str) -> int:
        """Make a project in *folder* named *name*, and list it; its index.

        Raises
        ------
        FileExistsError
            When the folder already holds a project.
        OSError
            When the folder cannot be made.
        """
        where = Path(os.path.abspath(os.path.expanduser(folder)))
        new_project(where, name)
        with self.lock:
            return self._add(where.resolve())

    def listing(self, jobs: JobList) -> list[dict[str, Any]]:
        """Each project's row on the Projects page."""
        self.refresh()
        with self.lock:
            watches = list(self.watches)
        rows = []
        for index, watch in enumerate(watches):
            project = watch.read()
            if project is None:
                continue
            started = watch.brain_jobs(jobs)
            words = [watcher.status()["word"] for _, watcher in started.values()]
            changed = [watcher.last_change() for _, watcher in started.values()]
            try:
                changed.append(project_file(watch.folder).stat().st_mtime)
            except OSError:
                pass
            rows.append(
                {
                    "index": index,
                    "name": project.name,
                    "folder": str(watch.folder),
                    "atlas": project.atlas,
                    "brains": len(project.brains),
                    "images": sum(len(b.images) for b in project.brains.values()),
                    "agents": len(project.agents),
                    "state": run_state(words, len(project.brains)),
                    "changed_at": max(changed, default=0.0),
                }
            )
        rows.sort(key=lambda row: -row["changed_at"])
        return rows

    def run(self, index: int, jobs: JobList) -> dict[str, Any] | None:
        """The Watch tab's view of a project's run: each brain's job (its index
        in *jobs*, status, progress and what its agent is doing now,
        :meth:`JobWatcher.doing`) and each agent's state, current brain and
        activity; None for an index the list does not hold."""
        watch = self.get(index)
        project = None if watch is None else watch.read()
        if watch is None or project is None:
            return None
        started = watch.brain_jobs(jobs)
        brains: dict[str, dict[str, Any]] = {}
        for name in project.brains:
            if name not in started:
                brains[name] = {
                    "job": None,
                    "status": "",
                    "sentence": "",
                    "doing": None,
                    "changed_at": 0.0,
                }
                continue
            job, watcher = started[name]
            watcher.poll()
            status = watcher.status()
            brains[name] = {
                "job": job,
                "status": status["word"],
                "sentence": status["sentence"],
                "doing": watcher.doing(),
                "changed_at": watcher.last_change(),
                "progress": watcher.progress(),
            }
        agents = {}
        for name, agent in project.agents.items():
            held = [brains[b] for b in agent.brains if b in brains]
            words = [b["status"] for b in held if b["status"]]
            own = [b for b in agent.brains if b in brains]
            busy = [b for b in own if brains[b]["doing"] is not None]
            newest = max(busy or own, key=lambda b: brains[b]["changed_at"], default=None)
            agents[name] = {
                "state": run_state(words, len(held)),
                "current": newest if newest and brains[newest]["job"] is not None else None,
                "sentence": brains[newest]["sentence"] if newest else "",
                "doing": brains[newest]["doing"] if newest else None,
            }
        return {"brains": brains, "agents": agents}
