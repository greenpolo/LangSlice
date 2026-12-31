"""A project: one experiment's brains, the agents that register them, and what they are asked.

A person makes a project in the LangSlice window, or their main agent does with
``langslice project FOLDER ...``. Both edit one file, ``langslice-project.json`` in
the folder the person chose, and each sees the other's changes as the file changes.
The folder also holds ``brains/`` (one folder per brain) and ``agents/`` (one per
agent).
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast, get_args

from filelock import FileLock
from pydantic import Field, JsonValue, TypeAdapter, ValidationError, model_validator

from langslice.core.sections.cells import cell_channels
from langslice.core.sections.discovery import IMAGE_EXTENSIONS, discover_slices, natural_key
from langslice.core.sections.reading import read_pixel_size_um
from langslice.core.sections.slides import slide_stem
from langslice.core.space import Plane
from langslice.core.stack.section import WRITTEN
from langslice.job.converting import converted_from
from langslice.job.folder.recent import remember_project
from langslice.job.settings.spec import (
    ALL_TASKS,
    DEFAULT_ATLAS,
    JobSpec,
    PositionSpec,
    Strict,
    Task,
    read_inputs,
)
from langslice.job.stack_files import stored_stack
from langslice.runtime.files import write_json_atomic

PROJECT_FILE = "langslice-project.json"
PROJECT_LOCK = ".langslice-project.lock"
BRAINS_DIR = "brains"
AGENTS_DIR = "agents"
PROJECT_FORMAT = 1
SEARCH_OFF = (
    "Do not run searches for sections' positions or cutting angles: place every section's "
    "position and angles by eye."
)
ProjectSetting = Literal[
    "name",
    "atlas",
    "plane",
    "thickness_um",
    "interval_um",
    "pixel_size_um",
    "tasks",
    "instructions",
    "exports",
    "programs",
    "review",
]
PROJECT_SETTINGS: tuple[ProjectSetting, ...] = get_args(ProjectSetting)
BrainFact = Literal[
    "atlas",
    "plane",
    "thickness_um",
    "interval_um",
    "pixel_size_um",
    "stain",
    "registration",
    "notes",
    "cells",
]
BRAIN_FACTS: tuple[BrainFact, ...] = get_args(BrainFact)
ExportProgram = Literal["quint", "dmc-brainmap", "abba", "qupath", "fiji", "napari"]
EXPORT_PROGRAMS: tuple[ExportProgram, ...] = (
    "quint",
    "dmc-brainmap",
    "abba",
    "qupath",
    "fiji",
    "napari",
)
AgentProgram = Literal["claude-code", "codex", "antigravity"]
AGENT_PROGRAMS: tuple[AgentProgram, ...] = ("claude-code", "codex", "antigravity")


class ProjectCells(Strict):
    """One channel of a brain's cell maps, its job's ``inputs.cells`` entry
    (:mod:`langslice.core.sections.cells`): the channel's name, what it marks, its
    cells as a folder of files (each matched to a section by name) or as one table
    (each row's section in ``section_column``), and the units of their coordinates:
    pixels of the section images (``px``), micrometres (``um``), or pixels of another
    size (``px`` with ``pixel_size_um``).
    """

    channel: str
    marker: str = ""
    folder: str = ""
    table: str = ""
    section_column: str = ""
    units: Literal["px", "um"] = "px"
    pixel_size_um: float | None = None

    @model_validator(mode="after")
    def _readable(self) -> Self:
        cell_channels([self.entry()])
        return self

    def entry(self) -> dict[str, object]:
        """The channel as an ``inputs.cells`` entry."""
        entry: dict[str, object] = {"channel": self.channel, "units": self.units}
        if self.marker:
            entry["marker"] = self.marker
        if self.table:
            entry["table"] = self.table
            if self.section_column:
                entry["section_column"] = self.section_column
        elif self.folder:
            entry["folder"] = self.folder
        if self.pixel_size_um is not None:
            entry["pixel_size_um"] = self.pixel_size_um
        return entry

    def place(self) -> str:
        return self.table or self.folder


class ProjectBrain(Strict):
    """One brain: its image files in section order, and what differs from the project.

    ``registration`` is a file to start this brain from (the QuickNII,
    VisuAlign or DeepSlice JSON); ``stain`` and ``notes`` reach its agent as
    facts about the brain; ``cells`` are its cell maps, one per channel.
    """

    images: list[str] = Field(default_factory=list)
    atlas: str | None = None
    plane: Plane | None = None
    thickness_um: float | None = None
    interval_um: float | None = None
    pixel_size_um: float | dict[str, float] | None = None
    stain: str = ""
    registration: str = ""
    notes: str = ""
    cells: list[ProjectCells] = Field(default_factory=list)


class ProjectAgent(Strict):
    """One registration agent: the brains it registers, and the model and effort
    its launch asks for (empty: the main session's own)."""

    brains: list[str] = Field(default_factory=list)
    model: str = ""
    effort: str = ""


class ProjectReview(Strict):
    """The fresh-eyes review the person asked for on each submitted brain, run by the main
    agent: a reviewer that did not register the brain critiques it, the brain's agent fixes the
    worst problem it names, and a second reviewer, shown each section the fix changed twice
    without knowing which is which, decides where the fix stays. ``model`` and ``effort`` are
    the reviewers' (empty: the main session's own); ``rounds`` is the most rounds a brain gets.
    """

    model: str = ""
    effort: str = ""
    rounds: int = Field(default=2, ge=1, le=5)


class Project(Strict):
    """The project file's contents.

    ``thickness_um``, ``interval_um`` and ``pixel_size_um`` hold for every brain that
    sets none of its own. ``tasks`` are the steps asked for (``position`` places,
    ``transform`` aligns in plane, ``nonlinear`` warps); ``instructions`` is the
    person's own text to the agents, given as written; ``exports`` are the programs the
    person will open the results in (:data:`EXPORT_PROGRAMS`: the QUINT tools and
    VERSO, DMC-BrainMap, ABBA, QuPath, Fiji, napari), which the main agent prepares once a
    brain is checked. ``programs`` are the programs the person runs agents in
    (:data:`AGENT_PROGRAMS`), whose models the window offers for each agent; the main agent
    sets its own, and with none set the window offers those it finds installed.
    ``review`` (None: no review) is the fresh-eyes review of each brain once submitted
    (:class:`ProjectReview`).
    ``unsorted`` are image files added to the project but put in no brain yet (the
    window's **Add images**); no agent registers them. ``revision`` counts the writes
    (:func:`write_project`).
    """

    format: int = PROJECT_FORMAT
    revision: int = 0
    name: str
    atlas: str = DEFAULT_ATLAS
    plane: Plane = "coronal"
    thickness_um: float | None = None
    interval_um: float | None = None
    pixel_size_um: float | None = None
    tasks: list[Task] = Field(default_factory=lambda: list(ALL_TASKS))
    instructions: str = ""
    exports: list[ExportProgram] = Field(default_factory=list)
    programs: list[AgentProgram] = Field(default_factory=list)
    review: ProjectReview | None = None
    brains: dict[str, ProjectBrain] = Field(default_factory=dict)
    agents: dict[str, ProjectAgent] = Field(default_factory=dict)
    unsorted: list[str] = Field(default_factory=list)


class StaleProject(ValueError):
    """The project file changed since the project being written was read."""


@dataclass(frozen=True)
class Names:
    """What a brain or an agent may be called: its name is a folder's name.

    Letters, digits, spaces, ``_``, ``-`` and ``.``, not starting with a
    dot or a space, at most :attr:`max_length` characters.
    """

    pattern: re.Pattern[str] = re.compile(r"[A-Za-z0-9_\-][A-Za-z0-9 _.\-]*")
    max_length: int = 64


NAMES = Names()

_SECTION_NUMBER = re.compile(r"(?i)[ _\-.]*(?:section|slice|sec|sl|s)?[ _\-.]*(\d+)[a-z]?$")
_UNSAFE = re.compile(r"[^A-Za-z0-9 _.\-]+")
_DIGITS = re.compile(r"\d+")


def project_file(folder: str | os.PathLike[str]) -> Path:
    return Path(folder) / PROJECT_FILE


def brain_folder(folder: str | os.PathLike[str], brain: str) -> Path:
    return Path(folder) / BRAINS_DIR / brain


def agent_folder(folder: str | os.PathLike[str], agent: str) -> Path:
    return Path(folder) / AGENTS_DIR / agent


def read_project(folder: str | os.PathLike[str]) -> Project:
    """Read the project in *folder*; ``FileNotFoundError`` or ``ValueError`` if unreadable."""
    path = project_file(folder)
    text = path.read_text(encoding="utf-8")
    try:
        project = Project.model_validate_json(text)
    except ValidationError as exc:
        raise ValueError(f"{path} is not a LangSlice project: {exc}") from exc
    if project.format > PROJECT_FORMAT:
        raise ValueError(
            f"{path} was written by a newer LangSlice (format {project.format}); "
            "update LangSlice to open it."
        )
    return project


def write_project(folder: str | os.PathLike[str], project: Project) -> Project:
    """Write *project* into *folder* in one step, so a reader never sees half of it.

    *project* carries the revision it was read at; the file is written only while it
    still holds that revision, at the next one, and the project is returned at it.
    ``StaleProject`` when someone wrote it since: read it again and redo the change.
    """
    path = project_file(folder)
    with FileLock(str(Path(folder) / PROJECT_LOCK), timeout=30):
        if path.exists():
            held = read_project(folder).revision
            if held != project.revision:
                raise StaleProject(
                    f"{path} changed since it was read (revision {held}, not "
                    f"{project.revision}): read it again and redo the change."
                )
        written = project.model_copy(update={"revision": project.revision + 1})
        write_json_atomic(path, written.model_dump(mode="json"))
    return written


def new_project(folder: str | os.PathLike[str], name: str = "") -> Project:
    """Make a project in *folder* (made when missing), named *name* or after the folder,
    and add it to the projects this computer lists
    (:func:`~langslice.job.folder.recent.remember_project`). ``FileExistsError`` when
    the folder already holds a project.

    Its instructions start with :data:`SEARCH_OFF`: GPU searches for positions and angles
    cost the shared GPU half an hour or more and do not set them on stained histology, so a
    project starts with them off, and the person turns them on by deleting the line (the
    window's **Position and angle search** box).
    """
    where = Path(folder).expanduser().resolve()
    if project_file(where).exists():
        raise FileExistsError(f"{where} already holds a LangSlice project")
    for part in (where / BRAINS_DIR, where / AGENTS_DIR):
        part.mkdir(parents=True, exist_ok=True)
    project = write_project(where, Project(name=name or where.name, instructions=SEARCH_OFF))
    remember_project(where)
    return project


def image_files(paths: list[str]) -> list[str]:
    """The image files *paths* name (each folder's in natural order), absolute, each once.

    Slides and QuPath projects are not among them: they are converted first
    (:func:`langslice.job.converting.section_images`)."""
    found: list[str] = []
    for given in paths:
        path = os.path.abspath(os.path.expanduser(given))
        if os.path.isdir(path):
            found += discover_slices(path)
        elif os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS:
            found.append(path)
    return list(dict.fromkeys(found))


def _section_number(path: str) -> int | None:
    match = _SECTION_NUMBER.search(Path(path).stem)
    return None if match is None else int(match.group(1))


def _stem_key(path: str) -> str:
    return _SECTION_NUMBER.sub("", slide_stem(path)).strip(" _-.")


def grouped_as(path: str) -> tuple[str, Path]:
    """The name and the folder an image is grouped into brains by: its own, or for a converted
    section those of its slide, or the folder of the QuPath project it was listed in (a
    QuPath project is one brain)."""
    held = converted_from(path)
    if held is not None and held.qupath_project:
        folder = Path(held.qupath_project).parent
        return folder.name, folder
    source = held.source if held is not None else path
    return _stem_key(source), Path(source).parent


def _brain_keys(grouped: dict[str, tuple[str, Path]]) -> dict[str, str]:
    """Each file's proposed brain name before folders split it.

    The name is the one :func:`grouped_as` gives, else its folder's name. A folder whose files
    each keep a different name, the names differing only in their digits, numbers its sections
    before another number (Allen's ``s002_102127698``): the whole folder is one brain, named by
    the folder."""
    keys = {path: key or folder.name for path, (key, folder) in grouped.items()}
    by_folder: dict[Path, list[str]] = {}
    for path, (_, folder) in grouped.items():
        by_folder.setdefault(folder, []).append(path)
    for folder, members in by_folder.items():
        names = {keys[path] for path in members}
        if len(members) > 1 and len(names) == len(members):
            if len({_DIGITS.sub("", name) for name in names}) == 1:
                keys.update(dict.fromkeys(members, folder.name))
    return keys


def safe_name(text: str) -> str:
    """*text* as a brain or agent name (:class:`Names`): unsafe characters as ``_``."""
    cleaned = _UNSAFE.sub("_", text).strip(" ._")[: NAMES.max_length]
    return cleaned or "brain"


def propose_brains(files: list[str]) -> dict[str, list[str]]:
    """Group image files into brains."""
    by_key: dict[str, list[str]] = {}
    grouped = {path: grouped_as(path) for path in files}
    for path, key in _brain_keys(grouped).items():
        by_key.setdefault(key, []).append(path)
    groups: dict[str, list[str]] = {}
    for key, members in by_key.items():
        folders = {grouped[path][1] for path in members}
        numbers = Counter(_section_number(path) for path in members)
        repeated = any(count > 1 for number, count in numbers.items() if number is not None)
        if len(folders) > 1 and repeated:
            for path in members:
                parent = grouped[path][1].name
                name = parent if key == parent else f"{parent} {key}"
                groups.setdefault(safe_name(name), []).append(path)
        else:
            groups.setdefault(safe_name(key), []).extend(members)
    return {
        name: sorted(members, key=natural_key)
        for name, members in sorted(groups.items(), key=lambda item: natural_key(item[0]))
    }


def brain_of(project: Project, image: str) -> str | None:
    """The brain holding *image*, None when none does."""
    wanted = os.path.normcase(os.path.abspath(image))
    for name, brain in project.brains.items():
        if any(os.path.normcase(path) == wanted for path in brain.images):
            return name
    return None


def add_images(project: Project, paths: list[str], brain: str = "") -> Project:
    """Add the images *paths* name (files or folders) that no brain holds yet,
    unsorted ones among them.

    With *brain*, they go to that brain (made when new), after its images;
    without, into the brains :func:`propose_brains` gives, after the images
    a brain of that name already holds.
    """
    new = [path for path in image_files(paths) if brain_of(project, path) is None]
    groups = {brain: new} if brain else propose_brains(new)
    brains = dict(project.brains)
    for name, files in groups.items():
        if not files:
            continue
        held = brains.get(name, ProjectBrain())
        brains[name] = held.model_copy(update={"images": [*held.images, *files]})
    return project.model_copy(
        update={"brains": brains, "unsorted": _without(project.unsorted, new)}
    )


def add_unsorted(project: Project, paths: list[str]) -> Project:
    """Add the images *paths* name (files or folders) that the project does not
    hold yet to its unsorted images, in no brain."""
    held = {os.path.normcase(path) for path in project.unsorted}
    new = [
        path
        for path in image_files(paths)
        if brain_of(project, path) is None and os.path.normcase(path) not in held
    ]
    return project.model_copy(update={"unsorted": [*project.unsorted, *new]})


def _without(paths: list[str], images: list[str]) -> list[str]:
    keys = {os.path.normcase(os.path.abspath(path)) for path in images}
    return [path for path in paths if os.path.normcase(path) not in keys]


def _without_empty(project: Project, brains: dict[str, ProjectBrain]) -> Project:
    kept = {name: brain for name, brain in brains.items() if brain.images}
    agents = {
        name: agent.model_copy(update={"brains": [b for b in agent.brains if b in kept]})
        for name, agent in project.agents.items()
    }
    return project.model_copy(update={"brains": kept, "agents": agents})


def move_images(project: Project, images: list[str], to: str) -> Project:
    """Move *images* (from brains or the unsorted images) to brain *to* (made
    when new), after its images; a brain left without images is dropped, from
    its agent too."""
    wanted = [os.path.abspath(path) for path in images]
    brains = {
        name: brain.model_copy(update={"images": _without(brain.images, wanted)})
        for name, brain in project.brains.items()
    }
    held = brains.get(to, ProjectBrain())
    brains[to] = held.model_copy(update={"images": [*held.images, *wanted]})
    unsorted = _without(project.unsorted, wanted)
    return _without_empty(project.model_copy(update={"unsorted": unsorted}), brains)


def unsort_images(project: Project, images: list[str]) -> Project:
    """Take *images* out of their brains into the unsorted images; a brain left
    without images is dropped, from its agent too."""
    wanted = [os.path.abspath(path) for path in images if brain_of(project, path) is not None]
    brains = {
        name: brain.model_copy(update={"images": _without(brain.images, wanted)})
        for name, brain in project.brains.items()
    }
    unsorted = [*_without(project.unsorted, wanted), *wanted]
    return _without_empty(project.model_copy(update={"unsorted": unsorted}), brains)


def order_images(project: Project, brain: str, images: list[str]) -> Project:
    """Put brain *brain*'s images in the order *images* gives (the same files);
    ``KeyError`` for no such brain, ``ValueError`` when *images* is not exactly its
    images.
    """
    held = project.brains[brain]
    wanted = [os.path.abspath(path) for path in images]
    if sorted(map(os.path.normcase, wanted)) != sorted(map(os.path.normcase, held.images)):
        raise ValueError(f"the order must list exactly brain {brain}'s images")
    brains = {**project.brains, brain: held.model_copy(update={"images": wanted})}
    return project.model_copy(update={"brains": brains})


def rename_brain(project: Project, old: str, new: str) -> Project:
    """Call brain *old* *new*, on its agent too; ``KeyError`` for no brain *old*,
    ``ValueError`` when a brain is already called *new*.
    """
    if new in project.brains and new != old:
        raise ValueError(f"a brain is already called {new}")
    brains = {(new if name == old else name): b for name, b in project.brains.items()}
    if old not in project.brains:
        raise KeyError(old)
    agents = {
        name: agent.model_copy(update={"brains": [new if b == old else b for b in agent.brains]})
        for name, agent in project.agents.items()
    }
    return project.model_copy(update={"brains": brains, "agents": agents})


def assign(project: Project, brain: str, agent: str) -> Project:
    """Give brain *brain* to agent *agent* (made when new), taking it from any other."""
    agents = {
        name: held.model_copy(update={"brains": [b for b in held.brains if b != brain]})
        for name, held in project.agents.items()
    }
    held = agents.get(agent, ProjectAgent())
    agents[agent] = held.model_copy(update={"brains": [*held.brains, brain]})
    return project.model_copy(update={"agents": agents})


def unassigned(project: Project) -> list[str]:
    """The brains no agent registers."""
    taken = {brain for agent in project.agents.values() for brain in agent.brains}
    return [name for name in project.brains if name not in taken]


def section_ids(brain: ProjectBrain) -> dict[str, str]:
    """Each image's section name, in the brain's order: its file name, with its
    folder's name in front when two files of the brain share a name."""
    counts = Counter(os.path.basename(path).lower() for path in brain.images)
    named: dict[str, str] = {}
    for path in brain.images:
        name = os.path.basename(path)
        if counts[name.lower()] > 1:
            name = f"{safe_name(Path(path).parent.name)}_{name}"
        while name in named:
            name = f"_{name}"
        named[name] = path
    return named


def problems(project: Project) -> list[str]:
    """What keeps the project from a run, each said so a person can fix it;
    empty when nothing does. A brain's per-file pixel sizes may leave files
    out (those read their own tags) but may not name a file it lacks."""
    found: list[str] = []
    for kind, names in (("brain", project.brains), ("agent", project.agents)):
        for name in names:
            if len(name) > NAMES.max_length or not NAMES.pattern.fullmatch(name):
                found.append(f"{kind} name {name!r} cannot be a folder name")
    owners: dict[str, list[str]] = {}
    for name, brain in project.brains.items():
        if not brain.images:
            found.append(f"brain {name} has no images")
        for path in brain.images:
            owners.setdefault(os.path.normcase(path), []).append(name)
            if not os.path.isfile(path):
                found.append(f"brain {name}: {path} is missing")
        for cells in brain.cells:
            if not os.path.exists(cells.place()):
                found.append(f"brain {name}: cell map {cells.channel}'s {cells.place()} is missing")
        if isinstance(brain.pixel_size_um, dict):
            known = {*section_ids(brain), *(Path(path).name for path in brain.images)}
            stray = sorted(set(brain.pixel_size_um) - known)
            if stray:
                found.append(f"brain {name}: pixel sizes name files it lacks: {', '.join(stray)}")
        channels = Counter(cells.channel for cells in brain.cells)
        found += [f"brain {name} has two cell maps named {c}" for c, n in channels.items() if n > 1]
    found += [
        f"{path} is in brains {', '.join(names)}"
        for path, names in owners.items()
        if len(names) > 1
    ]
    taken: dict[str, list[str]] = {}
    for name, agent in project.agents.items():
        for brain in agent.brains:
            if brain not in project.brains:
                found.append(f"agent {name} names brain {brain}, which the project lacks")
            taken.setdefault(brain, []).append(name)
    found += [
        f"brain {brain} is on agents {', '.join(names)}"
        for brain, names in taken.items()
        if len(names) > 1
    ]
    return found


def unknown_pixel_sizes(project: Project) -> dict[str, list[str]]:
    """Each brain's image files with no pixel size: the project and the brain give
    none for them and their own tags say none (a PNG or a JPEG never does). Without
    one a section's micrometres are a guess, so the person is asked for it."""
    unknown: dict[str, list[str]] = {}
    for name, brain in project.brains.items():
        given = brain.pixel_size_um if brain.pixel_size_um is not None else project.pixel_size_um
        if given is not None and not isinstance(given, dict):
            continue
        sized = set(given or {})
        missing = [
            Path(path).name
            for section, path in section_ids(brain).items()
            if section not in sized
            and Path(path).name not in sized
            and read_pixel_size_um(path) is None
        ]
        if missing:
            unknown[name] = missing
    return unknown


def nothing_registered(folder: str | os.PathLike[str], brain: str) -> bool:
    """Whether brain *brain*'s job folder holds no registration yet, so remaking it from the
    project's settings loses no work: by its state files, no section holds a written
    position, a deformation, or a transform other than the one its inputs supplied. A folder
    without a state holds none; one whose state does not read is taken to hold work."""
    try:
        state = stored_stack(brain_folder(Path(folder).resolve(), brain))
    except (OSError, ValueError):
        return False
    if state is None:
        return True
    held = state.spec.get("inputs")
    try:
        given = read_inputs(cast("dict[str, Any]", held) if isinstance(held, dict) else {})
    except ValueError:
        return False
    for section in state.slices:
        if section.position_source == WRITTEN or section.deformation is not None:
            return False
        if section.transform is not None and section.transform != (given.transforms or {}).get(
            section.id
        ):
            return False
    return True


def brain_spec(folder: str | os.PathLike[str], project: Project, brain: str) -> JobSpec:
    """The job settings of brain *brain* of the project in *folder*; ``KeyError`` for no such brain.

    The brain's folder is both its job folder and its image folder: its images are the
    files it lists (:func:`section_ids`), wherever they are, so the job stays the
    brain's however the files are filed. Thickness, interval and pixel size are the
    brain's, else the project's (a brain's pixel size is one number, or ``{file name:
    um}`` for files that differ, a file it does not name reading its own tags); the
    steps asked for are the project's; its cell maps are the job's ``inputs.cells``. A
    brain's ``registration`` file is imported by the caller
    (``langslice.verbs.jobs.with_registration``).
    """
    held = project.brains[brain]
    where = str(brain_folder(Path(folder).resolve(), brain))
    thickness = held.thickness_um if held.thickness_um is not None else project.thickness_um
    interval = held.interval_um if held.interval_um is not None else project.interval_um
    pixel = held.pixel_size_um if held.pixel_size_um is not None else project.pixel_size_um
    files = section_ids(held)
    if isinstance(pixel, dict):
        pixel = {
            name: size
            for name, path in files.items()
            if (size := pixel.get(name, pixel.get(Path(path).name))) is not None
        }
    position = PositionSpec(
        thickness_um=None if thickness is None else round(thickness),
        interval_um=None if interval is None else round(interval),
    )
    inputs: dict[str, object] = {} if pixel is None else {"pixel_size_um": pixel}
    if held.cells:
        inputs["cells"] = [cells.entry() for cells in held.cells]
    return JobSpec.make(
        where,
        tasks=list(project.tasks),
        inputs=inputs,
        registration=bool(held.registration),
        job_dir=where,
        images=files,
        atlas=held.atlas or project.atlas,
        plane=held.plane or project.plane,
        position=position,
    )


def remove_agent(project: Project, agent: str) -> Project:
    """Drop agent *agent*; its brains are left on no agent."""
    agents = {name: held for name, held in project.agents.items() if name != agent}
    return project.model_copy(update={"agents": agents})


def unassign(project: Project, brain: str) -> Project:
    """Take brain *brain* off whichever agent registers it."""
    agents = {
        name: held.model_copy(update={"brains": [b for b in held.brains if b != brain]})
        for name, held in project.agents.items()
    }
    return project.model_copy(update={"agents": agents})


def remove_images(project: Project, images: list[str]) -> Project:
    """Take *images* out of the project, from brains or the unsorted images (the
    files stay where they are); a brain left without images is dropped, from
    its agent too."""
    brains = {
        name: brain.model_copy(update={"images": _without(brain.images, images)})
        for name, brain in project.brains.items()
    }
    unsorted = _without(project.unsorted, images)
    return _without_empty(project.model_copy(update={"unsorted": unsorted}), brains)


def _brain(project: Project, name: str) -> str:
    if name not in project.brains:
        raise ValueError(f"The project has no brain {name}.")
    return name


class AddImages(Strict):
    """Add images (files or folders) no brain holds yet: to *brain* (made when new), into the
    brains :func:`propose_brains` gives, one brain per folder (``group="folder"``), or to the
    unsorted images (``group="unsorted"``). ``preview`` asks the window for the counts only."""

    op: Literal["add"]
    paths: list[str]
    brain: str = ""
    group: Literal["folder", "unsorted"] | None = None
    preview: bool = False

    def apply(self, project: Project) -> Project:
        if self.group == "unsorted":
            return add_unsorted(project, self.paths)
        if self.group is None:
            return add_images(project, self.paths, self.brain)
        folders: dict[Path, list[str]] = {}
        for image in image_files(self.paths):
            folders.setdefault(grouped_as(image)[1], []).append(image)
        names: set[str] = set()
        for folder, images in folders.items():
            name = safe_name(folder.name)
            if name in names:
                raise ValueError(f"Two folders map to {name}. Add them separately and rename one.")
            names.add(name)
            project = add_images(project, images, name)
        return project


class MoveImages(Strict):
    """Move *images* to brain *to* (made when new), then put its images in *order*."""

    op: Literal["move"]
    images: list[str]
    to: str
    order: list[str] | None = None

    def apply(self, project: Project) -> Project:
        moved = move_images(project, self.images, self.to)
        return moved if self.order is None else order_images(moved, self.to, self.order)


class Unsort(Strict):
    """Take *images* out of their brains into the unsorted images."""

    op: Literal["unsort"]
    images: list[str]

    def apply(self, project: Project) -> Project:
        return unsort_images(project, self.images)


class Order(Strict):
    """Put brain *brain*'s images in the order *images* gives."""

    op: Literal["order"]
    brain: str
    images: list[str]

    def apply(self, project: Project) -> Project:
        return order_images(project, _brain(project, self.brain), self.images)


class Rename(Strict):
    """Call brain *brain* *to*."""

    op: Literal["rename"]
    brain: str
    to: str

    def apply(self, project: Project) -> Project:
        return rename_brain(project, _brain(project, self.brain), self.to)


class Merge(Strict):
    """Move every image of *brains* into brain *into*."""

    op: Literal["merge"]
    brains: list[str]
    into: str

    def apply(self, project: Project) -> Project:
        into = _brain(project, self.into)
        images = [
            path
            for name in self.brains
            if name != into and name in project.brains
            for path in project.brains[name].images
        ]
        return move_images(project, images, into) if images else project


class Remove(Strict):
    """Take *images* out of the project (the files stay where they are)."""

    op: Literal["remove"]
    images: list[str]

    def apply(self, project: Project) -> Project:
        return remove_images(project, self.images)


class Assign(Strict):
    """Give brain *brain* to agent *agent* (made when new), with the agent's *model* and
    *effort* when given."""

    op: Literal["assign"]
    brain: str
    agent: str
    model: str | None = None
    effort: str | None = None

    def apply(self, project: Project) -> Project:
        project = assign(project, _brain(project, self.brain), self.agent)
        return AgentSettings(
            op="agent",
            agent=self.agent,
            settings=AgentChanges(model=self.model, effort=self.effort),
        ).apply(project)


class Unassign(Strict):
    """Take brain *brain* off whichever agent registers it."""

    op: Literal["unassign"]
    brain: str

    def apply(self, project: Project) -> Project:
        return unassign(project, _brain(project, self.brain))


class AgentChanges(Strict):
    """An agent's settings to change; None leaves one as it is."""

    model: str | None = None
    effort: str | None = None


class AgentSettings(Strict):
    """Change agent *agent*'s model or effort (made when new)."""

    op: Literal["agent"]
    agent: str
    settings: AgentChanges

    def apply(self, project: Project) -> Project:
        held = project.agents.get(self.agent, ProjectAgent())
        updated = held.model_copy(update=self.settings.model_dump(exclude_none=True))
        return project.model_copy(update={"agents": {**project.agents, self.agent: updated}})


class RemoveAgent(Strict):
    """Drop agent *agent*; its brains are left on no agent."""

    op: Literal["remove_agent"]
    agent: str

    def apply(self, project: Project) -> Project:
        return remove_agent(project, self.agent)


class BrainFacts(Strict):
    """Change the facts of brain *brain*, or of each of *brains*; None gives a fact back to the
    project's. Each brain is checked as the project file checks it."""

    op: Literal["facts"]
    brain: str = ""
    brains: list[str] | None = None
    facts: dict[BrainFact, JsonValue]

    def apply(self, project: Project) -> Project:
        for name in [self.brain] if self.brains is None else self.brains:
            held = project.brains[_brain(project, name)]
            updated = ProjectBrain.model_validate({**held.model_dump(), **self.facts})
            project = project.model_copy(update={"brains": {**project.brains, name: updated}})
        return project


class ProjectSettings(Strict):
    """Change the project's settings, checked as the project file checks them."""

    op: Literal["settings"]
    settings: dict[ProjectSetting, JsonValue]

    def apply(self, project: Project) -> Project:
        return Project.model_validate({**project.model_dump(), **self.settings})


ProjectEdit = Annotated[
    AddImages
    | MoveImages
    | Unsort
    | Order
    | Rename
    | Merge
    | Remove
    | Assign
    | Unassign
    | AgentSettings
    | RemoveAgent
    | BrainFacts
    | ProjectSettings,
    Field(discriminator="op"),
]
"""One edit of a project, as the window sends it and the ``langslice project`` commands make it
(tagged by ``op``)."""
EDITS: TypeAdapter[ProjectEdit] = TypeAdapter(ProjectEdit)


def edited(project: Project, request: object) -> Project:
    """*project* with the edit *request* (:data:`ProjectEdit`) applied; ``ValueError`` (a
    ``ValidationError`` among them) for an edit that is malformed or does not apply."""
    return EDITS.validate_python(request).apply(project)
