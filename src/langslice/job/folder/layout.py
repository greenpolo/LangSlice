"""Where a job's files live: the job folder beside the images, and its names.

One stack, one job folder: ``<images>/langslice/``. Every host puts it next
to the images it hands LangSlice, so a job travels with its images and is found
without an id. Inside::

    job.lock             the write lock (:mod:`langslice.job.folder.lock`)
    job.json             settings (the JobSpec) + format_version; a saved
                         host job's own fields under "host"
    state.json           the state checkpoint (Stack, versioned)
    registration.json    its public rendering (public_files.py)
    review.json          the review comments a person drew in the LangSlice
                         window (review.py; not state, no undo step)
    history/undo.json    the undo and redo steps (undo_steps.py)
    sections/<name>/     per section (<name>: the image filename's stem)
        history.jsonl              every write that changed it (history.py)
        deformable/<key>/          applied deformation records
        views/<seq>_<tool>_<mode>/ pictures of this section the model saw
        coords.tif, labels.tif, labels_fiji.tif, labels.csv,
        residual.tif, maps.json,   the section's maps (by ``export_maps``
        cells_ccf.csv              only; submit does not write them)
    views/<seq>_<tool>_<mode>/     pictures of several sections (stack level)
    views.jsonl          append-only index of every saved picture
    views.seq            the picture and call numbers handed out (+ views.seq.lock)
    exports/             linear_results.json, spend.json (the agent run's spend),
                         quicknii.json and visualign.json
    logs/                events.jsonl (opens, plugins, every tool call's
                         tool_start / tool_end on every door), runs/ (the agent
                         CLI's background runs), work/ (each process's background
                         work, so every process sees it), calls.jsonl (the agent CLI's calls),
                         calls/ (each call's envelope), launches/ (the exact
                         launch prompts of `langslice job FOLDER launch`)
    trace/               agent transcripts: LangSlice's own agent's trace (also
                         when --trace-dir sends it elsewhere), and a coding
                         agent's session copied in by its harness plugin
                         (langslice.cli.transcripts)
    env/                 the job's own Python environment, made by
                         `langslice job FOLDER env`
                         (langslice.cli.job.environment)
    scripts/, scratch/   a coding agent's own scripts and other files
    AGENTS.md, CLAUDE.md the reference card for coding agents
    TOOLS.md             every verb's description and arguments (by `launch`)

Every path a job file stores is relative to the job folder
(:meth:`JobLayout.relative`), so the folder can move with its images.

:func:`locate_job_folder` picks the folder: ``JobSpec.job_dir`` when set
(exactly there), else ``<images>/langslice``, else, when the image folder
cannot be written, ``~/.langslice/jobs/<id>/`` (said once, recorded in the
id's index entry). :func:`check_owner` refuses a folder holding another
image folder's job.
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

JOB_DIRNAME = "langslice"
JOB_FILE = "job.json"
STATE_FILE = "state.json"
HISTORY_DIR = "history"
UNDO_FILE = "undo.json"
SECTION_HISTORY_FILE = "history.jsonl"
SECTIONS_DIR = "sections"
VIEWS_DIR = "views"
VIEWS_INDEX = "views.jsonl"
EXPORTS_DIR = "exports"
LOGS_DIR = "logs"
WORK_DIR = "work"
SCRIPTS_DIR = "scripts"
SCRATCH_DIR = "scratch"
EVENTS_FILE = "events.jsonl"
LAUNCHES_DIR = "launches"
TRACE_DIR = "trace"
ENV_DIR = "env"
PLUGINS_DIR = "plugins"
RESULTS_FILE = "linear_results.json"
SPEND_FILE = "spend.json"
DEFORMABLE_DIR = "deformable"
IMAGES_DIR = "images"
SECTION_VIEWS_DIR = "views"
REGISTRATION_FILE = "registration.json"
REVIEW_FILE = "review.json"

JOB_FORMAT_VERSION = 6
FORMAT_KEY = "format_version"


@dataclass(frozen=True)
class ImageModelSettings:
    """Name what a format-1 job's settings said of the image model.

    Format 1 was written by a LangSlice whose nonlinear task could trace
    borders with an image model: ``nonlinear`` named its provider, model and
    prompt, ``enabled`` and ``disabled`` could name the tool, and ``job.json``
    kept the model's profile beside the settings. Format 2 has none of them.
    """

    nonlinear_keys: tuple[str, ...] = ("provider", "image_model", "image_prompt")
    tool: str = "trace_borders"
    tool_lists: tuple[str, ...] = ("enabled", "disabled")
    profile_key: str = "image_model"
    no_provider: str = "none"


FORMAT_1 = ImageModelSettings()


def settings_1_to_2(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-1 job's settings as format 2.

    Parameters
    ----------
    spec
        The settings (a ``JobSpec``'s JSON form) at format 1; not changed.

    Returns
    -------
    dict
        The settings without the image model's keys of ``nonlinear`` and
        without the tracing tool in ``enabled`` and ``disabled``.
    """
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
    """Return what a format-1 job's settings asked of an image model.

    Parameters
    ----------
    spec
        The settings at format 1.

    Returns
    -------
    list of str
        ``nonlinear.<key> <value>`` per image-model key set to a model, and
        ``enabled trace_borders`` when the job switched the tool on; empty
        when the job ran without an image model.
    """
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
    """Whether the job folder can be made and written, without making it.

    An existing folder is probed with a temporary file; a missing one asks
    whether *image_folder* (its parent) can take a new folder.
    """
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

    *job_dir* given: exactly there (``JobSpec.job_dir``, ``--job-dir``).
    Otherwise ``<images>/langslice`` (:func:`job_folder_for`), unless that
    cannot be created or written (a read-only image folder): then
    ``~/.langslice/jobs/<id>/``, the id fixed by the image folder's path
    (:func:`langslice.job.folder.index.folder_id`, so a reopen finds it),
    said once through *emit* and, with *register*, recorded in the id's
    index entry.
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
    """The image folder a ``job.json`` record *held* (of the job folder
    *folder*) names, as an absolute path, or None when it names none.

    A relative value is under the job folder (:data:`IMAGES_ARE_PARENT`: its
    parent); an absolute one is taken as it is. Without one, the stored
    spec's ``image_folder``.
    """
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
    """Refuse a job folder that holds the job of ANOTHER image folder.

    Two jobs never share a folder silently; the same image folder's job is
    continued. The default job folder's images are its parent wherever it
    moves (:data:`IMAGES_ARE_PARENT`). An explicit folder whose image folder
    no longer exists is taken over by the images it is opened with (they
    moved: ``langslice job NEW_IMAGES init --job-dir FOLDER``). Raises
    ``ValueError``.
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
    """Make *name* (a :func:`_safe` one) a name Windows takes.

    A trailing dot or space becomes ``_``, and a device name gets ``_``
    after it (``aux_.png``).
    """
    if name.endswith((".", " ")):
        name = name.rstrip(". ") + "_"
    head, dot, rest = name.partition(".")
    if _RESERVED.fullmatch(head.rstrip(" ")):
        return f"{head}_{dot}{rest}"
    return name


def _distinct(order: list[str], bases: dict[str, str]) -> dict[str, str]:
    """Give each name its base as a folder, distinct ignoring case.

    A base an earlier name in *order* has gets the first ``_2``, ``_3``,
    ... that is no other name's base.
    """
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
    """Name the folder of every section among the images of one stack.

    A section's folder is its image filename's stem, or the whole filename
    when another image shares the stem ignoring case (``s1.png`` and
    ``s1.tif``). Characters a file system refuses become ``_``, a trailing
    dot or space becomes ``_``, and a name Windows reserves for a device
    (``CON``, ``aux``, ``nul.png``, ``COM1``) gets ``_`` after it. Two
    folders that would still be equal ignoring case (``S1.png`` and
    ``s1.png``, ``a?b`` and ``a_b``) are told apart: a filename none of
    these rules changed comes first, then sorted order; the first keeps
    the name, the next ones get ``_2``, ``_3``, ...

    Parameters
    ----------
    siblings
        The section filenames (or paths) of the stack.

    Returns
    -------
    dict of str to str
        Each filename's folder name; no two equal ignoring case.
    """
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
    """A section's folder name among *siblings* (:func:`section_dirnames`).

    A section that is not among *siblings* is named as if it were the stack's
    only image.
    """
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
    def undo_file(self) -> Path:
        """The undo and redo steps, ``history/undo.json``."""
        return self.history_dir / UNDO_FILE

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
    def work_dir(self) -> Path:
        """Where each process records its background work (:mod:`langslice.job.background`)."""
        return self.logs_dir / WORK_DIR

    @property
    def launches_dir(self) -> Path:
        return self.logs_dir / LAUNCHES_DIR

    @property
    def results_file(self) -> Path:
        return self.exports_dir / RESULTS_FILE

    @property
    def spend_file(self) -> Path:
        return self.exports_dir / SPEND_FILE

    @property
    def trace_dir(self) -> Path:
        return self.folder / TRACE_DIR

    @property
    def review_file(self) -> Path:
        """Return the review comments' file (:mod:`langslice.job.review`).

        Returns
        -------
        Path
            ``review.json`` in the job folder.
        """
        return self.folder / REVIEW_FILE

    @property
    def plugins_dir(self) -> Path:
        return self.folder / PLUGINS_DIR

    def plugin_dir(self, tool: str) -> Path:
        """The folder of plugin tool *tool* (``plugins/<tool>/``; made on use)."""
        return self.plugins_dir / tool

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
        """Return the path of a section's history.

        Parameters
        ----------
        section_id
            The section's filename.

        Returns
        -------
        Path
            Its ``history.jsonl``, appended to by every write.
        """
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
            with (self.logs_dir / EVENTS_FILE).open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        except OSError:
            pass


PICTURE_HALVES = {
    "left": "shown_left",
    "right": "shown_right",
    "top": "shown_top",
    "bottom": "shown_bottom",
}


def entries_2_to_3(entries: Any) -> Any:
    """Return a format-2 list of region entries as format 3.

    Up to format 2 (state format 8) a side named a half of the section's
    picture: ``left``, ``right``, ``top`` or ``bottom``. From format 3,
    ``left`` and ``right`` are the animal's hemispheres and a half of the
    picture is ``shown_left``, ``shown_right``, ``shown_top`` or
    ``shown_bottom``. An old entry keeps its meaning under its new name.

    Parameters
    ----------
    entries
        The entries as written; anything but a list is returned as it is.

    Returns
    -------
    list or the value given
    """
    if not isinstance(entries, list):
        return entries
    renamed: list[Any] = []
    for entry in entries:
        region, colon, side = str(entry).rpartition(":")
        half = PICTURE_HALVES.get(side.strip().lower())
        renamed.append(f"{region}:{half}" if colon and half else entry)
    return renamed


def settings_2_to_3(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-2 job's settings as format 3: the sides of
    ``inputs.damaged_regions`` renamed (:func:`entries_2_to_3`).

    Parameters
    ----------
    spec
        The settings as written at format 2; not changed.

    Returns
    -------
    dict
    """
    settings = dict(spec)
    inputs = settings.get("inputs")
    if isinstance(inputs, Mapping) and isinstance(inputs.get("damaged_regions"), Mapping):
        marks = {name: entries_2_to_3(held) for name, held in inputs["damaged_regions"].items()}
        settings["inputs"] = {**inputs, "damaged_regions": marks}
    return settings


ENGINE_REFS_3_TO_4: dict[str, str] = {
    f"langslice.engines.{name}.plugin:tools": f"langslice.engines._{name}.plugin:tools"
    for name in ("deepslice", "stalign", "spomialign", "emlddmm")
}


def settings_3_to_4(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-3 job's settings as format 4: the in-tree engines named
    by their private packages (:data:`ENGINE_REFS_3_TO_4`), as
    ``langslice.engines`` now holds the engines a script calls.

    Parameters
    ----------
    spec
        The settings as written at format 3; not changed.

    Returns
    -------
    dict
    """
    settings = dict(spec)
    plugins = settings.get("plugins")
    if isinstance(plugins, list):
        settings["plugins"] = [ENGINE_REFS_3_TO_4.get(str(ref), ref) for ref in plugins]
    config = settings.get("plugin_config")
    if isinstance(config, Mapping):
        settings["plugin_config"] = {
            ENGINE_REFS_3_TO_4.get(str(ref), ref): value for ref, value in config.items()
        }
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

ENGINE_REFS_GONE_AT_5 = frozenset(ENGINE_REFS_3_TO_4.values())
"""The in-tree engines' tool plugins, which format 5 no longer has."""


def settings_4_to_5(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-4 job's settings as format 5: ``enabled`` gone, as no
    tool starts off, ``transform.max_parallel`` gone, as no transform call
    takes sections, and the tools and engine plugins that no longer exist
    (:data:`TOOLS_GONE_AT_5`, :data:`ENGINE_REFS_GONE_AT_5`) dropped from
    ``disabled``, ``plugins`` and ``plugin_config``.

    Parameters
    ----------
    spec
        The settings as written at format 4; not changed.

    Returns
    -------
    dict
    """
    settings = {key: value for key, value in spec.items() if key != "enabled"}
    disabled = settings.get("disabled")
    if isinstance(disabled, list):
        settings["disabled"] = [name for name in disabled if name not in TOOLS_GONE_AT_5]
    plugins = settings.get("plugins")
    if isinstance(plugins, list):
        settings["plugins"] = [ref for ref in plugins if ref not in ENGINE_REFS_GONE_AT_5]
    config = settings.get("plugin_config")
    if isinstance(config, Mapping):
        settings["plugin_config"] = {
            ref: value for ref, value in config.items() if ref not in ENGINE_REFS_GONE_AT_5
        }
    transform = settings.get("transform")
    if isinstance(transform, Mapping):
        settings["transform"] = {
            key: value for key, value in transform.items() if key != "max_parallel"
        }
    return settings


@dataclass(frozen=True)
class KeptAtSix:
    """How a format-5 job's ``frozen`` properties read at format 6, as the
    instructions they stand for: format 6 has no frozen properties and no
    switched-off tools, and what the person wanted kept reaches the agent as a
    fact of the job (``JobSpec.facts``)."""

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
    """The facts a format-5 ``frozen`` mapping stands for, one per entry, in
    :attr:`KeptAtSix.words` order."""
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
    """Return a format-5 job's settings as format 6: ``disabled`` gone, as every
    run has every tool, and ``frozen`` gone, read as the facts it stands for
    (:func:`kept_facts`).

    Parameters
    ----------
    spec
        The settings as written at format 5; not changed.

    Returns
    -------
    dict
    """
    settings = {key: value for key, value in spec.items() if key not in ("disabled", "frozen")}
    frozen = spec.get("frozen")
    if isinstance(frozen, Mapping):
        held = settings.get("facts")
        facts = [str(fact) for fact in held] if isinstance(held, list) else []
        settings["facts"] = [*facts, *kept_facts(frozen)]
    return settings


def read_job_file(layout: JobLayout) -> dict[str, Any] | None:
    """``job.json``, or None when the folder has none.

    An older file is returned at the current format: a format-1 file's
    settings without the image model (:func:`settings_1_to_2`) and without the
    image model's profile, a format-2 file's region sides renamed
    (:func:`settings_2_to_3`), a format-3 file's engines renamed
    (:func:`settings_3_to_4`), a format-4 file's removed tools and
    ``enabled`` dropped (:func:`settings_4_to_5`), a format-5 file's
    switched-off tools dropped and its frozen properties read as facts
    (:func:`settings_5_to_6`).
    Nothing is written. Raises ``ValueError`` for a folder written by a newer
    LangSlice: it is refused, never guessed at.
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
    if version < 4 and isinstance(data.get("spec"), Mapping):
        data["spec"] = settings_3_to_4(data["spec"])
    if version < 5 and isinstance(data.get("spec"), Mapping):
        data["spec"] = settings_4_to_5(data["spec"])
    if version < 6 and isinstance(data.get("spec"), Mapping):
        data["spec"] = settings_5_to_6(data["spec"])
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
