"""Watching project files: what the window's project pages show."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.sections.reading import read_pixel_size_um
from langslice.gui.watch.jobs import JobList, JobWatcher
from langslice.job.converting import CONVERTED_DIR, Converting, describe_skipped, section_images
from langslice.job.folder.layout import JOB_FILE
from langslice.job.folder.recent import read, remember_project
from langslice.job.project import (
    PROJECT_SETTINGS,
    Project,
    StaleProjectError,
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
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})


@dataclass(frozen=True)
class Mark:
    """One thing the main agent changed in the project, seen at *at* (epoch seconds); ``kind`` is
    ``project``, ``brain``, ``order``, ``facts``, ``removed``, ``agent`` or ``removed-agent``."""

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


@dataclass(frozen=True)
class Chosen:
    """What a folder the person chose can be for a project: ``new`` (empty), ``project`` (it
    holds the project *name*), ``occupied`` (it holds *items* files and no project) or
    ``unreadable`` (it holds a project file that cannot be read, said in *error*)."""

    folder: str
    state: str
    name: str = ""
    items: int = 0
    error: str = ""


def chosen_folder(folder: str) -> Chosen:
    """What the folder *folder* can be for a project; ``NotADirectoryError`` for a file."""
    where = Path(os.path.abspath(os.path.expanduser(folder)))
    if project_file(where).is_file():
        try:
            return Chosen(str(where), "project", name=read_project(where).name)
        except (OSError, ValueError) as exc:
            return Chosen(str(where), "unreadable", error=str(exc))
    if where.exists() and not where.is_dir():
        raise NotADirectoryError(f"{where} is not a folder")
    items = 0 if not where.exists() else len(set(os.listdir(where)) - IGNORED_FILES)
    return Chosen(str(where), "occupied" if items else "new", items=items)


class PixelSizes:
    """Micrometres per pixel that image files record, each file reread only when it changed."""

    def __init__(self) -> None:
        self.known: dict[str, tuple[tuple[int, int], float | None]] = {}

    def of(self, path: str) -> float | None:
        """What *path* records, None for a file that records none or cannot be read."""
        try:
            info = os.stat(path)
        except OSError:
            return None
        stamp = (info.st_size, info.st_mtime_ns)
        held = self.known.get(path)
        if held is not None and held[0] == stamp:
            return held[1]
        size = read_pixel_size_um(path)
        self.known[path] = (stamp, size)
        return size

    def recorded(self, images: list[str]) -> dict[str, Any]:
        """What a brain's *images* record: the distinct sizes, files that record one, files."""
        sizes = [self.of(path) for path in images]
        found = sorted({float(f"{size:.6g}") for size in sizes if size is not None})
        return {
            "values": found,
            "files": sum(size is not None for size in sizes),
            "total": len(sizes),
        }


@dataclass
class Conversion:
    """The window's conversion of added slides (:meth:`ProjectWatch.convert`): whether it runs,
    the file and scene it is on with the percent of that scene done, how many section images it
    has given, and when it ended, the sources it left out and any error, in sentences."""

    active: bool = False
    file: str = ""
    scene: str = ""
    percent: int = 0
    done: int = 0
    left_out: str = ""
    error: str = ""


class ProjectWatch:
    """One project folder's file, reread when it changes."""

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
        self.pixels = PixelSizes()
        self.conversion = Conversion()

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
        """Apply *edit* to the project as its file holds it now and write the result.

        The change is the window's own, so it is not marked. When the main agent wrote the file in
        between (:class:`StaleProjectError`), the edit is applied again, up to
        :data:`WRITE_TRIES` times. ``FileNotFoundError`` when the file holds no readable project,
        :class:`StaleProjectError` when it kept changing; what *edit* raises passes through.
        """
        with self.lock:
            for _ in range(WRITE_TRIES):
                self._reread(force=True)
                if self.project is None:
                    raise FileNotFoundError(self.error or f"{self.folder} holds no project")
                try:
                    written = write_project(self.folder, edit(self.project))
                except StaleProjectError:
                    continue
                self._mine = written
                self._reread(force=True)
                return written
            raise StaleProjectError(f"{project_file(self.folder)} kept changing; try again.")

    def convert(
        self,
        paths: list[str],
        then: Callable[[list[str]], Callable[[Project], Project]],
        *,
        start: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        """Convert the slides and QuPath projects among *paths* into the project's ``converted``
        folder in the background, then write ``then(images)`` (the edit adding the section images
        they give). ``ValueError`` while a conversion runs. *start* runs the work (a new thread
        when None); :attr:`conversion` says how it goes and the view carries it."""
        with self.lock:
            if self.conversion.active:
                raise ValueError("Images are still being converted. Add more when they are done.")
            self.conversion = Conversion(active=True)
            self.version += 1

        def work() -> None:
            ended = Conversion(error="The conversion stopped; the window's log says why.")
            try:
                found = section_images(paths, self.folder / CONVERTED_DIR, progress=self._moved)
                if found.images:
                    self.write(then(found.images))
                ended = Conversion(done=len(found.images), left_out=describe_skipped(found.skipped))
            except IMAGE_FAILURES as exc:
                ended = Conversion(error=str(exc) or type(exc).__name__)
            finally:
                with self.lock:
                    self.conversion = ended
                    self.version += 1

        if start is None:
            threading.Thread(target=work, name="langslice-convert", daemon=True).start()
        else:
            start(work)

    def _moved(self, step: Converting) -> None:
        """Note a conversion's progress, as a new view version when the percent moved."""
        percent = round(step.fraction * 100)
        file = Path(step.source).name
        with self.lock:
            held = self.conversion
            if (held.file, held.scene, held.percent) == (file, step.scene, percent):
                return
            if held.file and (held.file, held.scene) != (file, step.scene):
                held.done += 1
            held.file, held.scene, held.percent = file, step.scene, percent
            self.version += 1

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
                "conversion": asdict(self.conversion),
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
            "unsorted": [
                {"path": path, "section": Path(path).name, "exists": os.path.isfile(path)}
                for path in project.unsorted
            ],
            "handoff": handoff(self.folder),
            "pixels": {
                name: self.pixels.recorded(brain.images) for name, brain in project.brains.items()
            },
        }

    def brain_jobs(self, jobs: JobList) -> dict[str, tuple[int, JobWatcher]]:
        """The brains whose registration has begun, each with its job's index and watcher."""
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
    """A project's or an agent's state from its brains' status words: ``Setting up``, ``Running``,
    ``Finished`` once every brain was submitted, else ``Waiting``."""
    if not words:
        return "Setting up"
    if "Running" in words:
        return "Running"
    if len(words) == brains and all(word == "Submitted" for word in words):
        return "Finished"
    return "Waiting"


class ProjectList:
    """The projects one window serves, newest first: its given folders and the recent file's."""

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
        """List the project in *folder* and remember it; its index (``ValueError`` if
        unreadable)."""
        where = Path(os.path.abspath(os.path.expanduser(folder)))
        read_project(where)
        remember_project(where)
        with self.lock:
            return self._add(where)

    def new(self, folder: str, name: str) -> tuple[int, bool]:
        """Make a project in the empty *folder* named *name* (the folder's name when empty), or
        list the project it already holds; its index and whether the folder held one already.
        ``ValueError`` for a folder that holds other files, or a project file that is
        unreadable."""
        found = chosen_folder(folder)
        if found.state == "project":
            return self.open(folder), True
        if found.state == "unreadable":
            raise ValueError(found.error)
        if found.state == "occupied":
            raise ValueError(
                f"{found.folder} already has files in it. Create a new folder and choose that."
            )
        where = Path(found.folder)
        new_project(where, name)
        with self.lock:
            return self._add(where.resolve()), False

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
        """The Run tab's view of a project's run: each brain's job (status, progress, what its
        agent is doing) and each agent's state, brain and activity; None for an unknown index."""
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
