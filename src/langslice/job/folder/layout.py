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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

JOB_DIRNAME = "langslice"
JOB_FILE = "job.json"
STATE_FILE = "state.json"
HISTORY_DIR = "history"
SECTION_HISTORY_FILE = "history.jsonl"
_BINARY = getattr(os, "O_BINARY", 0)
SECTIONS_DIR = "sections"
VIEWS_DIR = "views"
VIEWS_INDEX = "views.jsonl"
EXPORTS_DIR = "exports"
LOGS_DIR = "logs"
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


@dataclass(frozen=True)
class ImageModelSettings:
    """Name what a format-1 job's settings said of the image model (format 2 has none)."""

    nonlinear_keys: tuple[str, ...] = ("provider", "image_model", "image_prompt")
    tool: str = "trace_borders"
    tool_lists: tuple[str, ...] = ("enabled", "disabled")
    profile_key: str = "image_model"
    no_provider: str = "none"


FORMAT_1 = ImageModelSettings()


def settings_1_to_2(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-1 job's settings as format 2, without the image model's keys."""
    settings = dict(spec)
    nonlinear = settings.get("nonlinear")
    if isinstance(nonlinear, Mapping):
        settings["nonlinear"] = {
            key: value for key, value in nonlinear.items() if key not in FORMAT_1.nonlinear_keys
        }
    for name in FORMAT_1.tool_lists:
        held = settings.get(name)
        if isinstance(held, list):
            settings[name] = [item for item in held if item != FORMAT_1.tool]
    return settings


def image_model_named(spec: Mapping[str, Any]) -> list[str]:
    """List what a format-1 job's settings asked of an image model; empty when none."""
    named: list[str] = []
    nonlinear = spec.get("nonlinear")
    if isinstance(nonlinear, Mapping):
        for key in FORMAT_1.nonlinear_keys:
            value = nonlinear.get(key)
            if value is not None and value != FORMAT_1.no_provider:
                named.append(
                    f"nonlinear.{key} {value}" if key != "image_prompt" else f"nonlinear.{key}"
                )
    enabled = spec.get("enabled")
    if isinstance(enabled, list) and FORMAT_1.tool in enabled:
        named.append(f"enabled {FORMAT_1.tool}")
    return named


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
        value = (
            (held.get("spec") or {}).get("image_folder")
            if isinstance(held.get("spec"), dict)
            else None
        )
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
    raw: dict[str, str] = {}
    for name in names:
        stem = Path(name).stem
        if stems[stem.casefold()] > 1:
            raw[name] = name
        else:
            raw[name] = stem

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
    def state_file(self) -> Path:
        return self.folder / STATE_FILE

    @property
    def history_dir(self) -> Path:
        return self.folder / HISTORY_DIR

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

    def section_history(self, section_id: str) -> Path:
        """Return the path of a section's ``history.jsonl``, appended to by every write."""
        return self.section_dir(section_id) / SECTION_HISTORY_FILE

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
        from langslice.job.state_file import relative_to

        return relative_to(self.folder)(os.path.abspath(os.fspath(path)))

    def resolve(self, ref: str | os.PathLike[str]) -> Path:
        """A stored path as a real one: relative ones are under the job folder."""
        path = Path(os.fspath(ref))
        return path if path.is_absolute() else self.folder / path

    def ensure(self) -> None:
        """Create the job folder and its fixed subfolders."""
        for folder in (
            self.folder,
            self.history_dir,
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


PICTURE_HALVES = {
    "left": "shown_left",
    "right": "shown_right",
    "top": "shown_top",
    "bottom": "shown_bottom",
}


def entries_2_to_3(entries: Any) -> Any:
    """Return a format-2 list of region entries as format 3 (``left`` -> ``shown_left`` etc.)."""
    if not isinstance(entries, list):
        return entries
    renamed: list[Any] = []
    for entry in entries:
        region, colon, side = str(entry).rpartition(":")
        half = PICTURE_HALVES.get(side.strip().lower())
        renamed.append(f"{region}:{half}" if colon and half else entry)
    return renamed


def settings_2_to_3(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-2 job's settings as format 3: damaged-region sides renamed."""
    settings = dict(spec)
    inputs = settings.get("inputs")
    if isinstance(inputs, Mapping) and isinstance(inputs.get("damaged_regions"), Mapping):
        marks = {name: entries_2_to_3(held) for name, held in inputs["damaged_regions"].items()}
        settings["inputs"] = {**inputs, "damaged_regions": marks}
    return settings


TOOLS_GONE_AT_5 = frozenset(
    {
        "grep_atlas",
        "grep_atlas_view",
        "list_files",
        "search_files",
        "read_file",
        "position_sections",
        "interactive_transform",
        "make_mask",
        "note",
        "undo",
        "redo",
        "elastix_affine",
        "fireants_syn",
        "deepslice_place",
        "stalign_lddmm",
        "stalign_plane_search",
        "spomialign",
        "emlddmm_stack",
        "emlddmm_plane",
    }
)
"""The tools a format-4 job could name that format 5 no longer has: the job
methods a script already has in the library, the file tools, and the engine
tools, whose engines a script calls through ``langslice.engines``."""


def settings_4_to_5(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-4 job's settings as format 5: removed tools and ``enabled`` dropped."""
    settings = {key: value for key, value in spec.items() if key != "enabled"}
    disabled = settings.get("disabled")
    if isinstance(disabled, list):
        settings["disabled"] = [name for name in disabled if name not in TOOLS_GONE_AT_5]
    transform = settings.get("transform")
    if isinstance(transform, Mapping):
        settings["transform"] = {
            key: value for key, value in transform.items() if key != "max_parallel"
        }
    return settings


@dataclass(frozen=True)
class KeptAtSix:
    """How a format-5 job's ``frozen`` properties read at format 6: as facts of the job
    (``JobSpec.facts``), since format 6 has no frozen properties."""

    every: str = "*"
    words: tuple[tuple[str, str], ...] = (
        ("position", "position"),
        ("angles", "cutting angles"),
        ("orientation", "orientation (flip and quarter turn)"),
        ("affine", "in-plane transform"),
        ("deformation", "deformation"),
        ("damage", "damage marks"),
    )
    sentence: str = (
        "Keep the {properties} of {sections} as the job gave them: the person checked them."
    )


KEPT_AT_6 = KeptAtSix()


def kept_facts(frozen: Mapping[str, Any]) -> list[str]:
    """The facts a format-5 ``frozen`` mapping stands for, in :attr:`KeptAtSix.words` order."""
    named = dict(KEPT_AT_6.words)
    facts: list[str] = []
    for key, held in frozen.items():
        props = [
            named[name] for name, _w in KEPT_AT_6.words if isinstance(held, list) and name in held
        ]
        if not props:
            continue
        listed = ", ".join(props[:-1]) + " and " + props[-1] if len(props) > 1 else props[0]
        who = "every section" if key == KEPT_AT_6.every else str(key)
        facts.append(KEPT_AT_6.sentence.format(properties=listed, sections=who))
    return facts


def settings_5_to_6(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-5 job's settings as format 6: ``disabled`` gone, ``frozen`` read as facts."""
    settings = {key: value for key, value in spec.items() if key not in ("disabled", "frozen")}
    frozen = spec.get("frozen")
    if isinstance(frozen, Mapping):
        held = settings.get("facts")
        facts = [str(fact) for fact in held] if isinstance(held, list) else []
        settings["facts"] = [*facts, *kept_facts(frozen)]
    return settings


REMOVED_SETTINGS = ("plugins", "plugin_config", "out", "agent_mode")


def settings_6_to_7(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-6 job's settings as format 7, without settings LangSlice no longer has."""
    return {key: value for key, value in spec.items() if key not in REMOVED_SETTINGS}


def read_job_file(layout: JobLayout) -> dict[str, Any] | None:
    """``job.json``, or None when the folder has none.

    An older file is returned at the current format through the ``settings_N_to_M`` steps;
    nothing is written. Raises ``ValueError`` for a folder written by a newer LangSlice.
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
    if version < 2:
        data = {key: value for key, value in data.items() if key != FORMAT_1.profile_key}
        if isinstance(data.get("spec"), Mapping):
            data["spec"] = settings_1_to_2(data["spec"])
    if version < 3 and isinstance(data.get("spec"), Mapping):
        data["spec"] = settings_2_to_3(data["spec"])
    if version < 5 and isinstance(data.get("spec"), Mapping):
        data["spec"] = settings_4_to_5(data["spec"])
    if version < 6 and isinstance(data.get("spec"), Mapping):
        data["spec"] = settings_5_to_6(data["spec"])
    if version < 7 and isinstance(data.get("spec"), Mapping):
        data["spec"] = settings_6_to_7(data["spec"])
    data[FORMAT_KEY] = JOB_FORMAT_VERSION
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
