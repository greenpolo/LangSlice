"""Where a job's files live: the job folder beside the images (``<images>/langslice/``).

Every host puts it next to the images it hands LangSlice, so a job travels with its images and
is found without an id.
"""

from __future__ import annotations

import json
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

JOB_DIRNAME = "langslice"
JOB_FILE = "job.json"
_BINARY = getattr(os, "O_BINARY", 0)
SECTIONS_DIR = "sections"
VIEWS_DIR = "views"
VIEWS_INDEX = "views.jsonl"
EXPORTS_DIR = "exports"
LOGS_DIR = "logs"
PARTIAL_DIR = "partial"
SCRIPTS_DIR = "scripts"
SCRATCH_DIR = "scratch"
EVENTS_FILE = "events.jsonl"
LAUNCHES_DIR = "launches"
TRACE_DIR = "trace"
ENV_DIR = "env"
LAYERS_DIR = "layers"
SPEND_FILE = "spend.json"
DEFORMABLE_DIR = "deformable"
IMAGES_DIR = "images"
SECTION_VIEWS_DIR = "views"
REGISTRATION_FILE = "registration.json"
REVIEW_FILE = "review.json"

JOB_FORMAT_VERSION = 7
FORMAT_KEY = "format_version"


_UNSAFE = re.compile(r"[\x00-\x1f/\\:*?\"<>|]")
_RESERVED = re.compile(r"CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³]", re.IGNORECASE)


def job_folder_for(image_folder: str | os.PathLike[str]) -> Path:
    """``<image_folder>/langslice`` (absolute)."""
    return Path(os.path.abspath(os.fspath(image_folder))) / JOB_DIRNAME


def writable(folder: Path, image_folder: Path) -> bool:
    """Whether the job folder can be made and written, without making it."""
    parent = folder if folder.exists() else image_folder
    try:
        handle, probe = tempfile.mkstemp(dir=parent, prefix=".write-probe-")
        os.close(handle)
        os.unlink(probe)
        return True
    except OSError:
        return False


def locate_job_folder(
    image_folder: str | os.PathLike[str],
    job_dir: str | os.PathLike[str] | None = None,
    *,
    emit: Callable[[str], None] | None = None,
    register: bool = True,
) -> Path:
    """The job folder for a job on *image_folder*.

    *job_dir* given: exactly there. Otherwise ``<images>/langslice``, unless that cannot be
    created or written (a read-only image folder): then ``~/.langslice/jobs/<id>/``, the id
    fixed by the image folder's path so a reopen finds it, said once through *emit* and, with
    *register*, recorded in the id's index entry.
    """
    from langslice.job.folder import index

    if job_dir:
        return Path(os.path.abspath(os.path.expanduser(os.fspath(job_dir))))
    images = Path(os.path.abspath(os.fspath(image_folder)))
    folder = job_folder_for(images)
    if writable(folder, images):
        return folder
    root = index.default_root()
    job_id = index.folder_id(images)
    target = root / job_id
    fallback = {"image_folder": str(images), "reason": f"{folder} cannot be created or written"}
    if emit is not None:
        emit(
            f"[job] {folder} cannot be created or written; the job folder is {target} "
            f"(job id {job_id})"
        )
    if register:
        held = index.lookup(root, job_id)
        if held is None or held.get("job_folder") != str(target) or "fallback" not in held:
            index.register(root, job_id, target, fallback=fallback)
    return target


IMAGES_ARE_PARENT = ".."


def stored_image_folder(layout: JobLayout) -> str | None:
    """What ``job.json`` stores as the image folder of *layout*."""
    if layout.image_folder is None:
        return None
    if layout.folder == job_folder_for(layout.image_folder):
        return IMAGES_ARE_PARENT
    return str(layout.image_folder)


def held_image_folder(folder: Path, held: dict[str, Any]) -> Path | None:
    """The image folder a ``job.json`` record names, as an absolute path, or None."""
    value = held.get("image_folder")
    if not isinstance(value, str) or not value:
        spec = held.get("spec")
        value = spec.get("image_folder") if isinstance(spec, dict) else None
        if not isinstance(value, str) or not value:
            return None
    path = Path(value)
    if not path.is_absolute():
        return Path(os.path.normpath(os.path.join(os.path.abspath(folder), value)))
    return path


def check_owner(layout: JobLayout) -> None:
    """Refuse a job folder that holds the job of ANOTHER image folder (``ValueError``).

    The same image folder's job is continued. An explicit folder whose image folder no longer
    exists is taken over by the images it is opened with (they moved).
    """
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
    cleaned = _UNSAFE.sub("_", name).strip().lstrip(".")
    return cleaned or "_"


def _windows_name(name: str) -> str:
    """Make *name* (a :func:`_safe` one) a name Windows takes."""
    if name.endswith((".", " ")):
        name = name.rstrip(". ") + "_"
    head, dot, rest = name.partition(".")
    if _RESERVED.fullmatch(head.rstrip(" ")):
        return f"{head}_{dot}{rest}"
    return name


def _distinct(order: list[str], bases: dict[str, str]) -> dict[str, str]:
    """Give each name its base as a folder, distinct ignoring case."""
    every_base = {base.casefold() for base in bases.values()}
    assigned: set[str] = set()
    folders: dict[str, str] = {}
    for name in order:
        folder = bases[name]
        n = 1
        while folder.casefold() in assigned:
            n += 1
            folder = f"{bases[name]}_{n}"
            if folder.casefold() in every_base:
                folder = bases[name]
        assigned.add(folder.casefold())
        folders[name] = folder
    return folders


def section_dirnames(siblings: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Name the folder of every section among the images of one stack."""
    names = sorted({Path(sibling).name for sibling in siblings})
    stems = Counter(Path(name).stem.casefold() for name in names)
    raw = {
        name: name if stems[Path(name).stem.casefold()] > 1 else Path(name).stem for name in names
    }
    bases = {name: _windows_name(_safe(text)) for name, text in raw.items()}
    order = sorted(names, key=lambda name: (bases[name] != raw[name], name))
    return _distinct(order, bases)


def section_dirname(section_id: str, siblings: list[str] | tuple[str, ...] = ()) -> str:
    """A section's folder name among *siblings*; alone if not among them."""
    name = Path(section_id).name
    folders = section_dirnames(siblings)
    if name in folders:
        return folders[name]
    return section_dirnames([name])[name]


@dataclass
class JobLayout:
    """The job folder of one stack and the names inside it."""

    folder: Path
    image_folder: Path | None = None
    _names: dict[str, str] | None = field(default=None, repr=False)

    @property
    def job_file(self) -> Path:
        return self.folder / JOB_FILE

    @property
    def sections_dir(self) -> Path:
        return self.folder / SECTIONS_DIR

    @property
    def views_dir(self) -> Path:
        return self.folder / VIEWS_DIR

    @property
    def views_index(self) -> Path:
        return self.folder / VIEWS_INDEX

    @property
    def exports_dir(self) -> Path:
        return self.folder / EXPORTS_DIR

    @property
    def scripts_dir(self) -> Path:
        """Where a coding agent keeps the scripts it writes for the job."""
        return self.folder / SCRIPTS_DIR

    @property
    def scratch_dir(self) -> Path:
        """Where a coding agent keeps its other files for the job."""
        return self.folder / SCRATCH_DIR

    @property
    def logs_dir(self) -> Path:
        return self.folder / LOGS_DIR

    @property
    def partial_dir(self) -> Path:
        """Where an engine call over several candidates keeps each finished one while it runs."""
        return self.logs_dir / PARTIAL_DIR

    @property
    def launches_dir(self) -> Path:
        return self.logs_dir / LAUNCHES_DIR

    @property
    def spend_file(self) -> Path:
        return self.exports_dir / SPEND_FILE

    @property
    def trace_dir(self) -> Path:
        return self.folder / TRACE_DIR

    @property
    def review_file(self) -> Path:
        """Return the review comments' file, ``review.json`` in the job folder."""
        return self.folder / REVIEW_FILE

    @property
    def layers_dir(self) -> Path:
        """The folder of the layers a script leaves (:mod:`langslice.job.layer_store`)."""
        return self.folder / LAYERS_DIR

    def _listed(self) -> list[str]:
        """The section names ``job.json`` lists (a project's brain), empty when it lists none."""
        try:
            held = json.loads(self.job_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        spec = held.get("spec") if isinstance(held, dict) else None
        images = spec.get("images") if isinstance(spec, dict) else None
        return [str(name) for name in images] if isinstance(images, dict) else []

    def _siblings(self) -> list[str]:
        listed = self._listed()
        if listed:
            return listed
        if self.image_folder is None or not self.image_folder.is_dir():
            return []
        from langslice.core.sections.discovery import discover_slices

        return [os.path.basename(path) for path in discover_slices(str(self.image_folder))]

    def section_name(self, section_id: str) -> str:
        """The folder name of *section_id* under ``sections/``."""
        if self._names is None:
            self._names = section_dirnames(self._siblings())
        name = self._names.get(Path(section_id).name)
        return name if name is not None else section_dirname(section_id)

    def section_dir(self, section_id: str) -> Path:
        return self.sections_dir / self.section_name(section_id)

    def deformable_dir(self, section_id: str) -> Path:
        """Where a section's applied deformation records live (one per key)."""
        return self.section_dir(section_id) / DEFORMABLE_DIR

    def images_dir(self, section_id: str) -> Path:
        """Where a section's made images live (``<name>.png``; never deleted)."""
        return self.section_dir(section_id) / IMAGES_DIR

    def section_views_dir(self, section_id: str) -> Path:
        return self.section_dir(section_id) / SECTION_VIEWS_DIR

    def relative(self, path: str | os.PathLike[str]) -> str:
        """*path* as job files store it: relative to the job folder (POSIX
        separators) when inside it; an outside path stays absolute."""
        return relative_to(self.folder)(os.path.abspath(os.fspath(path)))

    def resolve(self, ref: str | os.PathLike[str]) -> Path:
        """A stored path as a real one: relative ones are under the job folder."""
        path = Path(os.fspath(ref))
        return path if path.is_absolute() else self.folder / path

    def ensure(self) -> None:
        """Create the job folder and its fixed subfolders."""
        for folder in (
            self.folder,
            self.sections_dir,
            self.views_dir,
            self.exports_dir,
            self.logs_dir,
            self.scripts_dir,
            self.scratch_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)

    def log_event(self, kind: str, **fields: Any) -> None:
        """Append one line to ``logs/events.jsonl``; a failure is not fatal."""
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            record = {"kind": kind, **fields, "at": datetime.now(UTC).isoformat(timespec="seconds")}
            line = (json.dumps(record, default=str) + "\n").encode("utf-8")
            events = self.logs_dir / EVENTS_FILE
            with FileLock(str(events) + ".lock", timeout=30):
                descriptor = os.open(events, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _BINARY)
                try:
                    os.write(descriptor, line)
                finally:
                    os.close(descriptor)
        except (OSError, Timeout):
            pass


def relative_to(root: str | os.PathLike[str]) -> Callable[[str], str]:
    """A path converter: paths inside *root* become relative (POSIX separators), others stay."""
    bases = list(dict.fromkeys((os.path.abspath(root), os.path.realpath(root))))

    def convert(value: str) -> str:
        if not os.path.isabs(value):
            return value
        for base in bases:
            for spelled in dict.fromkeys((os.path.abspath(value), os.path.realpath(value))):
                try:
                    inside = os.path.commonpath([spelled, base]) == base
                except ValueError:
                    continue
                if inside:
                    return os.path.relpath(spelled, base).replace(os.sep, "/")
        return value

    return convert


def read_job_file(layout: JobLayout) -> dict[str, Any] | None:
    """``job.json``, or None when the folder has none.

    Raises ``ValueError`` for a folder written by an older or a newer LangSlice.
    """
    try:
        data = json.loads(layout.job_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        raise ValueError(f"{layout.job_file} does not hold a LangSlice job")
    version = data.get(FORMAT_KEY)
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"{layout.job_file} has an unreadable format_version {version!r}")
    if version > JOB_FORMAT_VERSION:
        raise ValueError(
            f"This job folder was written by a newer LangSlice (format {version}; this "
            f"version reads up to {JOB_FORMAT_VERSION}). Update LangSlice to open it."
        )
    if version < JOB_FORMAT_VERSION:
        raise ValueError(
            f"{layout.job_file} was made by a LangSlice older than 0.3.0 (format {version}; "
            f"this version reads format {JOB_FORMAT_VERSION}). Start a new job in another folder."
        )
    return data


def write_job_file(layout: JobLayout, **fields: Any) -> dict[str, Any]:
    """Write ``job.json``: *fields* over what it holds (``created_at`` and any
    field not given are kept), at the current format version."""
    from langslice.runtime.files import write_json_atomic

    held = read_job_file(layout) or {}
    record = {**held, **fields, FORMAT_KEY: JOB_FORMAT_VERSION}
    record.setdefault("created_at", datetime.now(UTC).isoformat(timespec="seconds"))
    if layout.image_folder is not None:
        record["image_folder"] = stored_image_folder(layout)
    write_json_atomic(str(layout.job_file), dict(sorted(record.items())))
    return record
