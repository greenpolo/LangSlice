"""Where a job's files live: the job folder beside its images (``<images>/langslice/``), so a
job travels with its images and is found without an id."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout
from pydantic import TypeAdapter

from langslice.job.folder.events import Event
from langslice.runtime.files import write_json_atomic

JOB_DIRNAME = "langslice"
JOB_FILE = "job.json"
VIEWS_DIR = "views"
VIEWS_INDEX = "views.jsonl"
LOGS_DIR = "logs"
EVENTS_FILE = "events.jsonl"
ENV_DIR = "env"
REGISTRATION_FILE = "registration.json"
REVIEW_FILE = "review.json"
IMAGES_ARE_PARENT = ".."
JOB_FORMAT_VERSION = 7
FORMAT_KEY = "format_version"
_JSON_OBJECT: TypeAdapter[dict[str, Any]] = TypeAdapter(dict[str, Any])
_BINARY = getattr(os, "O_BINARY", 0)
_UNSAFE = re.compile(r"[\x00-\x1f/\\:*?\"<>|]")
_RESERVED = re.compile(r"CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³]", re.IGNORECASE)


def job_folder_for(image_folder: str | os.PathLike[str]) -> Path:
    """``<image_folder>/langslice`` (absolute)."""
    return Path(os.path.abspath(os.fspath(image_folder))) / JOB_DIRNAME


def locate_job_folder(
    image_folder: str | os.PathLike[str],
    job_dir: str | os.PathLike[str] | None = None,
    *,
    emit: Callable[[str], None] | None = None,
) -> Path:
    """*job_dir* when given; else ``<images>/langslice``, or, when that cannot be written,
    ``~/.langslice/jobs/<id>/`` (the id fixed by the image folder's path), said through *emit*."""
    if job_dir:
        return Path(os.path.abspath(os.path.expanduser(os.fspath(job_dir))))
    images = Path(os.path.abspath(os.fspath(image_folder)))
    folder = job_folder_for(images)
    try:
        handle, probe = tempfile.mkstemp(dir=folder if folder.exists() else images)
        os.close(handle)
        os.unlink(probe)
        return folder
    except OSError:
        pass
    job_id = hashlib.sha256(str(images).encode()).hexdigest()[:12]
    target = Path.home() / ".langslice" / "jobs" / job_id
    if emit is not None:
        emit(
            f"[job] {folder} cannot be created or written; the job folder is {target} "
            f"(job id {job_id})"
        )
    return target


def held_image_folder(folder: Path, held: dict[str, Any]) -> Path | None:
    """The image folder a ``job.json`` record names, as an absolute path, or None."""
    spec: dict[str, Any] = held["spec"] if isinstance(held.get("spec"), dict) else {}
    value: object = held.get("image_folder") or spec.get("image_folder")
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else Path(os.path.normpath(os.path.abspath(folder) / path))


def check_owner(layout: JobLayout) -> None:
    """Refuse (``ValueError``) a job folder holding the job of another image folder that still
    exists; one whose images are gone is taken over (they moved)."""
    held = read_job_file(layout)
    if held is None or layout.image_folder is None:
        return
    owner = held_image_folder(layout.folder, held)
    if owner is None or not owner.is_dir():
        return
    if os.path.realpath(owner) != os.path.realpath(layout.image_folder):
        raise ValueError(
            f"{layout.folder} already holds the job of {owner}, not of {layout.image_folder}. "
            "Choose another job folder (--job-dir) for this one."
        )


def _safe(name: str) -> str:
    """*name* as a folder name every system takes."""
    name = _UNSAFE.sub("_", name).strip().lstrip(".") or "_"
    if name.endswith((".", " ")):
        name = name.rstrip(". ") + "_"
    head, dot, rest = name.partition(".")
    return f"{head}_{dot}{rest}" if _RESERVED.fullmatch(head.rstrip(" ")) else name


def section_dirnames(siblings: list[str] | tuple[str, ...]) -> dict[str, str]:
    """The folder of every section among the images of one stack: its stem (its name when two
    share a stem), made safe, distinct ignoring case."""
    names = sorted({Path(sibling).name for sibling in siblings})
    stems = Counter(Path(name).stem.casefold() for name in names)
    raw = {n: n if stems[Path(n).stem.casefold()] > 1 else Path(n).stem for n in names}
    bases = {name: _safe(text) for name, text in raw.items()}
    every_base = {base.casefold() for base in bases.values()}
    assigned: set[str] = set()
    folders: dict[str, str] = {}
    for name in sorted(names, key=lambda name: (bases[name] != raw[name], name)):
        folder, n = bases[name], 1
        while folder.casefold() in assigned:
            n += 1
            folder = f"{bases[name]}_{n}"
            if folder.casefold() in every_base:
                folder = bases[name]
        assigned.add(folder.casefold())
        folders[name] = folder
    return folders


def section_dirname(section_id: str, siblings: list[str] | tuple[str, ...] = ()) -> str:
    """A section's folder name among *siblings*; alone if not among them."""
    name = Path(section_id).name
    return section_dirnames(siblings).get(name) or section_dirnames([name])[name]


@dataclass
class JobLayout:
    """The job folder of one stack and the names inside it."""

    folder: Path
    image_folder: Path | None = None
    _names: dict[str, str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.job_file = self.folder / JOB_FILE
        self.sections_dir = self.folder / "sections"
        self.views_dir = self.folder / VIEWS_DIR
        self.views_index = self.folder / VIEWS_INDEX
        self.exports_dir = self.folder / "exports"
        self.scripts_dir = self.folder / "scripts"
        self.scratch_dir = self.folder / "scratch"
        self.logs_dir = self.folder / LOGS_DIR
        self.partial_dir = self.logs_dir / "partial"
        self.launches_dir = self.logs_dir / "launches"
        self.trace_dir = self.folder / "trace"
        self.review_file = self.folder / REVIEW_FILE

    def _siblings(self) -> list[str]:
        """The section names ``job.json`` lists (a project's brain), else the image folder's."""
        try:
            held = read_job_file(self) or {}
        except (OSError, ValueError):
            held = {}
        spec: dict[str, Any] = held["spec"] if isinstance(held.get("spec"), dict) else {}
        images: dict[str, object] = spec.get("images") or {}
        if images:
            return [str(name) for name in images]
        if self.image_folder is None or not self.image_folder.is_dir():
            return []
        from langslice.core.sections.discovery import discover_slices

        return [os.path.basename(path) for path in discover_slices(str(self.image_folder))]

    def section_name(self, section_id: str) -> str:
        """The folder name of *section_id* under ``sections/``."""
        if self._names is None:
            self._names = section_dirnames(self._siblings())
        return self._names.get(Path(section_id).name) or section_dirname(section_id)

    def section_dir(self, section_id: str) -> Path:
        """``sections/<name>``."""
        return self.sections_dir / self.section_name(section_id)

    def deformable_dir(self, section_id: str) -> Path:
        """Where a section's deformation records live (one per key)."""
        return self.section_dir(section_id) / "deformable"

    def section_views_dir(self, section_id: str) -> Path:
        """Where the pictures of one section are saved."""
        return self.section_dir(section_id) / "views"

    def relative(self, path: str | os.PathLike[str]) -> str:
        """*path* as job files store it: relative to the job folder (POSIX separators) when
        inside it, else absolute."""
        text: str = os.fspath(path)
        value = os.path.abspath(text)
        for base in dict.fromkeys((os.path.abspath(self.folder), os.path.realpath(self.folder))):
            for spelled in dict.fromkeys((value, os.path.realpath(value))):
                try:
                    if os.path.commonpath([spelled, base]) == base:
                        return os.path.relpath(spelled, base).replace(os.sep, "/")
                except ValueError:
                    continue
        return value

    def resolve(self, ref: str | os.PathLike[str]) -> Path:
        """A stored path as a real one: relative ones are under the job folder."""
        path = Path(os.fspath(ref))
        return path if path.is_absolute() else self.folder / path

    def ensure(self) -> None:
        """Create the job folder and its fixed subfolders."""
        for folder in (self.sections_dir, self.views_dir, self.exports_dir, self.logs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self.scripts_dir.mkdir(exist_ok=True)
        self.scratch_dir.mkdir(exist_ok=True)

    def log(self, event: Event) -> None:
        """Append *event*, stamped now, as one line of ``logs/events.jsonl``; a failure is not
        fatal."""
        at = datetime.now(UTC).isoformat(timespec="seconds")
        line = (event.model_copy(update={"at": at}).model_dump_json() + "\n").encode("utf-8")
        events = self.logs_dir / EVENTS_FILE
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(str(events) + ".lock", timeout=30):
                descriptor = os.open(events, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _BINARY)
                try:
                    os.write(descriptor, line)
                finally:
                    os.close(descriptor)
        except (OSError, Timeout):
            pass


def versioned(path: Path, readable: tuple[int, ...]) -> tuple[int, dict[str, Any]]:
    """``(format, fields)`` of the JSON file *path*; ``ValueError`` for a format none of
    *readable* names, saying what to do."""
    held = _JSON_OBJECT.validate_json(path.read_bytes())
    found = held.pop(FORMAT_KEY, 0)
    if not isinstance(found, int) or isinstance(found, bool) or found < 0:
        raise ValueError(f"{path}: unreadable format_version {found!r}")
    if found > max(readable):
        raise ValueError(
            f"{path} was written by a newer LangSlice (format {found}; this version reads "
            f"format {max(readable)}). Update LangSlice to open it."
        )
    if found not in readable:
        raise ValueError(
            f"{path} was made by a LangSlice older than 0.3.0 (format {found}; this version "
            f"reads format {min(readable)} and later) and cannot be opened. Start a new job in "
            "another folder."
        )
    return found, held


def read_job_file(layout: JobLayout) -> dict[str, Any] | None:
    """``job.json``, or None when the folder has none; ``ValueError`` for one of another
    format."""
    try:
        _version, held = versioned(layout.job_file, (JOB_FORMAT_VERSION,))
    except FileNotFoundError:
        return None
    return {**held, FORMAT_KEY: JOB_FORMAT_VERSION}


def write_job_file(layout: JobLayout, **fields: Any) -> None:
    """Write ``job.json``: *fields* over what it holds (``created_at`` and any field not given
    kept), at the current format version."""
    record = {**(read_job_file(layout) or {}), **fields, FORMAT_KEY: JOB_FORMAT_VERSION}
    record.setdefault("created_at", datetime.now(UTC).isoformat(timespec="seconds"))
    if layout.image_folder is not None:
        same = layout.folder == job_folder_for(layout.image_folder)
        record["image_folder"] = IMAGES_ARE_PARENT if same else str(layout.image_folder)
    write_json_atomic(str(layout.job_file), dict(sorted(record.items())))
