"""A project: one experiment's brains, the agents that register them, and what they are asked.

The window and ``langslice project FOLDER ...`` edit one file, ``langslice-project.json`` in the
folder the person chose, beside ``brains/`` (a folder per brain) and ``agents/`` (one per agent).
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from filelock import FileLock
from pydantic import Field, JsonValue, TypeAdapter, ValidationError, model_validator

from langslice.core.sections.cells import cell_channels
from langslice.core.sections.discovery import IMAGE_EXTENSIONS, discover_slices, natural_key
from langslice.core.sections.reading import read_pixel_size_um
from langslice.core.sections.slides import slide_stem
from langslice.core.space import Plane
from langslice.core.stack.affine import StoredAffine
from langslice.core.stack.section import WRITTEN
from langslice.job.converting import converted_from
from langslice.job.folder.opening import read_spec
from langslice.job.folder.recent import remember_project
from langslice.job.settings.spec import (
    ALL_TASKS,
    DEFAULT_ATLAS,
    JobSpec,
    PositionSpec,
    Strict,
    Task,
    absolute_path,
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
AgentProgram = Literal["claude-code", "codex", "antigravity"]
AGENT_PROGRAMS: tuple[AgentProgram, ...] = get_args(AgentProgram)
NAME_PATTERN = re.compile(r"[A-Za-z0-9_\-][A-Za-z0-9 _.\-]*")
"""A brain's or an agent's name is a folder's: letters, digits, spaces, ``_-.``, not starting
with a dot or a space."""
MAX_NAME_LENGTH = 64
SECTION_NUMBER = re.compile(r"(?i)[ _\-.]*(?:section|slice|sec|sl|s)?[ _\-.]*(\d+)[a-z]?$")
UNSAFE = re.compile(r"[^A-Za-z0-9 _.\-]+")
DIGITS = re.compile(r"\d+")


class ProjectCells(Strict):
    """One channel of a brain's cell maps (its job's ``inputs.cells`` entry): what it marks, its
    cells as a folder of files or one table (each row's section in ``section_column``), and the
    units of their coordinates (``px`` of the section images, or of ``pixel_size_um``; ``um``)."""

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

    def entry(self) -> dict[str, JsonValue]:
        """The channel as an ``inputs.cells`` entry."""
        left_out = {"channel", "units", "folder" if self.table else "section_column"}
        given = self.model_dump(exclude_defaults=True, exclude=left_out)
        return {"channel": self.channel, "units": self.units, **given}

    def place(self) -> str:
        return self.table or self.folder


class ProjectBrain(Strict):
    """One brain: its image files in section order, and what differs from the project
    (``registration`` a QuickNII, VisuAlign or DeepSlice file to start from; ``stain`` and
    ``notes`` reach its agent)."""

    images: list[str] = Field(default_factory=list[str])
    atlas: str | None = None
    plane: Plane | None = None
    thickness_um: float | None = None
    interval_um: float | None = None
    pixel_size_um: float | dict[str, float] | None = None
    stain: str = ""
    registration: str = ""
    notes: str = ""
    cells: list[ProjectCells] = Field(default_factory=list[ProjectCells])


class ProjectAgent(Strict):
    """One registration agent: its brains, and the model and effort its launch asks for
    (empty: the main session's own)."""

    brains: list[str] = Field(default_factory=list[str])
    model: str = ""
    effort: str = ""


class ProjectReview(Strict):
    """The fresh-eyes review of each submitted brain: a reviewer that did not register it
    critiques it, its agent fixes the worst problem, and a second reviewer, shown each changed
    section twice blind, decides where the fix stays. ``model`` and ``effort`` are the
    reviewers' (empty: the main session's); ``rounds`` is the most a brain gets."""

    model: str = ""
    effort: str = ""
    rounds: int = Field(default=2, ge=1, le=5)


class Project(Strict):
    """The project file's contents. Thickness, interval and pixel size hold for every brain that
    sets none; ``tasks`` are the steps asked; ``instructions`` the person's words to the agents;
    ``exports`` the programs the results go to; ``programs`` those the person runs agents in;
    ``review`` the fresh-eyes review (None: none); ``unsorted`` images in no brain yet;
    ``revision`` counts the writes."""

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
    exports: list[ExportProgram] = Field(default_factory=list[ExportProgram])
    programs: list[AgentProgram] = Field(default_factory=list[AgentProgram])
    review: ProjectReview | None = None
    brains: dict[str, ProjectBrain] = Field(default_factory=dict[str, ProjectBrain])
    agents: dict[str, ProjectAgent] = Field(default_factory=dict[str, ProjectAgent])
    unsorted: list[str] = Field(default_factory=list[str])


class StaleProjectError(ValueError):
    """The project file changed since the project being written was read."""


def project_file(folder: str | os.PathLike[str]) -> Path:
    return Path(folder) / PROJECT_FILE


def brain_folder(folder: str | os.PathLike[str], brain: str) -> Path:
    return Path(folder) / BRAINS_DIR / brain


def agent_folder(folder: str | os.PathLike[str], agent: str) -> Path:
    return Path(folder) / AGENTS_DIR / agent


def read_project(folder: str | os.PathLike[str]) -> Project:
    """Read the project in *folder*; ``FileNotFoundError`` or ``ValueError`` if unreadable."""
    path = project_file(folder)
    try:
        project = Project.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"{path} is not a LangSlice project: {exc}") from exc
    if project.format > PROJECT_FORMAT:
        raise ValueError(
            f"{path} was written by a newer LangSlice (format {project.format}); "
            "update LangSlice to open it."
        )
    return project


def write_project(folder: str | os.PathLike[str], project: Project) -> Project:
    """Write *project* in one step, only while the file still holds the revision it was read at;
    the project at the next revision. ``StaleProjectError`` when someone wrote it since."""
    path = project_file(folder)
    with FileLock(str(Path(folder) / PROJECT_LOCK), timeout=30):
        if path.exists() and (held := read_project(folder).revision) != project.revision:
            raise StaleProjectError(
                f"{path} changed since it was read (revision {held}, not "
                f"{project.revision}): read it again and redo the change."
            )
        written = project.model_copy(update={"revision": project.revision + 1})
        write_json_atomic(path, written.model_dump(mode="json"))
    return written


def new_project(folder: str | os.PathLike[str], name: str = "") -> Project:
    """Make a project in *folder* (made when missing), named *name* or after the folder, and
    remember it; ``FileExistsError`` when the folder holds one. Its instructions start with
    :data:`SEARCH_OFF`: GPU searches cost the shared GPU half an hour or more and do not set
    positions and angles on stained histology."""
    where = Path(folder).expanduser().resolve()
    if project_file(where).exists():
        raise FileExistsError(f"{where} already holds a LangSlice project")
    for part in (where / BRAINS_DIR, where / AGENTS_DIR):
        part.mkdir(parents=True, exist_ok=True)
    project = write_project(where, Project(name=name or where.name, instructions=SEARCH_OFF))
    remember_project(where)
    return project


def image_files(paths: list[str]) -> list[str]:
    """The image files *paths* name (each folder's in natural order), absolute, each once."""
    found: list[str] = []
    for given in paths:
        path = absolute_path(given)
        if Path(path).is_dir():
            found += discover_slices(path)
        elif Path(path).suffix.lower() in IMAGE_EXTENSIONS:
            found.append(path)
    return list(dict.fromkeys(found))


def grouped_as(path: str) -> tuple[str, Path]:
    """The name and folder an image is grouped into brains by: its own, its slide's for a
    converted section, or its QuPath project's folder (a QuPath project is one brain)."""
    held = converted_from(path)
    if held is not None and held.qupath_project:
        folder = Path(held.qupath_project).parent
        return folder.name, folder
    source = held.source if held is not None else path
    return SECTION_NUMBER.sub("", slide_stem(source)).strip(" _-."), Path(source).parent


def safe_name(text: str) -> str:
    """*text* as a brain or agent name: unsafe characters as ``_``."""
    return UNSAFE.sub("_", text).strip(" ._")[:MAX_NAME_LENGTH] or "brain"


def propose_brains(files: list[str]) -> dict[str, list[str]]:
    """Group image files into brains by the name before their section number, else their
    folder's. A folder whose names differ only in digits (Allen's ``s002_102127698``) is one
    brain; one name over folders with repeated section numbers splits by folder."""
    grouped = {path: grouped_as(path) for path in files}
    keys = {path: key or folder.name for path, (key, folder) in grouped.items()}
    by_folder: dict[Path, list[str]] = {}
    for path, (_, folder) in grouped.items():
        by_folder.setdefault(folder, []).append(path)
    for folder, members in by_folder.items():
        names = {keys[path] for path in members}
        if 1 < len(members) == len(names) and len({DIGITS.sub("", n) for n in names}) == 1:
            keys.update(dict.fromkeys(members, folder.name))
    by_key: dict[str, list[str]] = {}
    for path, key in keys.items():
        by_key.setdefault(key, []).append(path)
    groups: dict[str, list[str]] = {}
    for key, members in by_key.items():
        numbers = Counter(
            int(match.group(1))
            for path in members
            if (match := SECTION_NUMBER.search(Path(path).stem))
        )
        if len({grouped[path][1] for path in members}) > 1 and max(numbers.values(), default=0) > 1:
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
    wanted = os.path.normcase(absolute_path(image))
    for name, brain in project.brains.items():
        if any(os.path.normcase(path) == wanted for path in brain.images):
            return name
    return None


def add_images(project: Project, paths: list[str], brain: str = "") -> Project:
    """Add the images *paths* name that no brain holds yet, unsorted ones among them: to *brain*
    (made when new), else into the brains :func:`propose_brains` gives, after their images."""
    new = [path for path in image_files(paths) if brain_of(project, path) is None]
    brains = dict(project.brains)
    for name, files in ({brain: new} if brain else propose_brains(new)).items():
        if files:
            held = brains.get(name, ProjectBrain())
            brains[name] = held.model_copy(update={"images": [*held.images, *files]})
    unsorted = _without(project.unsorted, new)
    return project.model_copy(update={"brains": brains, "unsorted": unsorted})


def _without(paths: list[str], images: list[str]) -> list[str]:
    keys = {os.path.normcase(absolute_path(path)) for path in images}
    return [path for path in paths if os.path.normcase(path) not in keys]


def _out(project: Project, images: list[str]) -> dict[str, ProjectBrain]:
    return {
        name: brain.model_copy(update={"images": _without(brain.images, images)})
        for name, brain in project.brains.items()
    }


def _with(project: Project, brains: dict[str, ProjectBrain], unsorted: list[str]) -> Project:
    """*project* with *brains* and *unsorted*; a brain left empty is dropped, from its agent
    too."""
    kept = {name: brain for name, brain in brains.items() if brain.images}
    agents = {
        name: agent.model_copy(update={"brains": [b for b in agent.brains if b in kept]})
        for name, agent in project.agents.items()
    }
    return project.model_copy(update={"brains": kept, "agents": agents, "unsorted": unsorted})


def move_images(project: Project, images: list[str], to: str) -> Project:
    """Move *images* (from brains or the unsorted ones) to brain *to* (made when new), after its
    images; a brain left empty is dropped."""
    wanted = [absolute_path(path) for path in images]
    brains = _out(project, wanted)
    held = brains.get(to, ProjectBrain())
    brains[to] = held.model_copy(update={"images": [*held.images, *wanted]})
    return _with(project, brains, _without(project.unsorted, wanted))


def assign(project: Project, brain: str, agent: str) -> Project:
    """Give *brain* to *agent* (made when new), taking it from any other; to none when empty."""
    agents = {
        name: held.model_copy(update={"brains": [b for b in held.brains if b != brain]})
        for name, held in project.agents.items()
    }
    if agent:
        held = agents.get(agent, ProjectAgent())
        agents[agent] = held.model_copy(update={"brains": [*held.brains, brain]})
    return project.model_copy(update={"agents": agents})


def unassigned(project: Project) -> list[str]:
    """The brains no agent registers."""
    taken = {brain for agent in project.agents.values() for brain in agent.brains}
    return [name for name in project.brains if name not in taken]


def section_ids(brain: ProjectBrain) -> dict[str, str]:
    """Each image's section name, in the brain's order: its file name, with its folder's name in
    front when two files of the brain share a name."""
    counts = Counter(Path(path).name.lower() for path in brain.images)
    named: dict[str, str] = {}
    for path in brain.images:
        name = Path(path).name
        if counts[name.lower()] > 1:
            name = f"{safe_name(Path(path).parent.name)}_{name}"
        while name in named:
            name = f"_{name}"
        named[name] = path
    return named


def _brain_problems(name: str, brain: ProjectBrain) -> list[str]:
    found = [] if brain.images else [f"brain {name} has no images"]
    found += [
        f"brain {name}: {path} is missing" for path in brain.images if not Path(path).is_file()
    ]
    found += [
        f"brain {name}: cell map {cells.channel}'s {cells.place()} is missing"
        for cells in brain.cells
        if not Path(cells.place()).exists()
    ]
    if isinstance(brain.pixel_size_um, dict):
        known = {*section_ids(brain), *(Path(path).name for path in brain.images)}
        if stray := sorted(set(brain.pixel_size_um) - known):
            found.append(f"brain {name}: pixel sizes name files it lacks: {', '.join(stray)}")
    channels = Counter(cells.channel for cells in brain.cells)
    return found + [
        f"brain {name} has two cell maps named {c}" for c, n in channels.items() if n > 1
    ]


def problems(project: Project) -> list[str]:
    """What keeps the project from a run, each said so a person can fix it; empty when nothing
    does. A brain's pixel sizes may leave files out but may not name a file it lacks."""
    found = [
        f"{kind} name {name!r} cannot be a folder name"
        for kind, names in (("brain", project.brains), ("agent", project.agents))
        for name in names
        if len(name) > MAX_NAME_LENGTH or not NAME_PATTERN.fullmatch(name)
    ]
    owners: dict[str, list[str]] = {}
    for name, brain in project.brains.items():
        found += _brain_problems(name, brain)
        for path in brain.images:
            owners.setdefault(os.path.normcase(path), []).append(name)
    found += [f"{p} is in brains {', '.join(n)}" for p, n in owners.items() if len(n) > 1]
    taken: dict[str, list[str]] = {}
    for name, agent in project.agents.items():
        for brain in agent.brains:
            if brain not in project.brains:
                found.append(f"agent {name} names brain {brain}, which the project lacks")
            taken.setdefault(brain, []).append(name)
    found += [f"brain {b} is on agents {', '.join(n)}" for b, n in taken.items() if len(n) > 1]
    return found


def unknown_pixel_sizes(project: Project) -> dict[str, list[str]]:
    """Each brain's image files with no pixel size: neither the project, the brain nor their own
    tags give one (a PNG or a JPEG never does), so the person is asked."""
    unknown: dict[str, list[str]] = {}
    for name, brain in project.brains.items():
        given = brain.pixel_size_um if brain.pixel_size_um is not None else project.pixel_size_um
        if given is not None and not isinstance(given, dict):
            continue
        sized = set(given or {})
        missing = [
            Path(path).name
            for section, path in section_ids(brain).items()
            if not {section, Path(path).name} & sized and read_pixel_size_um(path) is None
        ]
        if missing:
            unknown[name] = missing
    return unknown


def nothing_registered(folder: str | os.PathLike[str], brain: str) -> bool:
    """Whether *brain*'s job holds no registration yet (no written position, no deformation, no
    transform but the one its inputs supplied), so remaking it loses no work; a folder whose
    state does not read is taken to hold work."""
    where = brain_folder(Path(folder).resolve(), brain)
    try:
        state = stored_stack(where)
        if state is None:
            return True
        given = read_spec(where).inputs.transforms or {}
    except (OSError, LookupError, ValueError, TypeError):
        return False

    def made(affine: StoredAffine | None) -> tuple[str | None, str | None] | None:
        return None if affine is None else (affine.kind, affine.note)

    return not any(
        section.position_source == WRITTEN
        or section.deformation is not None
        or made(section.transform) not in (None, made(given.get(section.id)))
        for section in state.slices
    )


def brain_spec(folder: str | os.PathLike[str], project: Project, brain: str) -> JobSpec:
    """The job settings of *brain*: its folder is both its job folder and its image folder,
    its images the files it lists (:func:`section_ids`); thickness, interval and pixel size are
    the brain's, else the project's (``{file name: um}`` for files that differ); its cell maps
    are ``inputs.cells``. Its ``registration`` file is imported by the caller. ``KeyError`` for
    no such brain."""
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
    inputs: dict[str, object] = {} if pixel is None else {"pixel_size_um": pixel}
    if held.cells:
        inputs["cells"] = [cells.entry() for cells in held.cells]
    return JobSpec.make(
        where,
        tasks=project.tasks,
        inputs=inputs,
        registration=bool(held.registration),
        job_dir=where,
        images=files,
        atlas=held.atlas or project.atlas,
        plane=held.plane or project.plane,
        position=PositionSpec(
            thickness_um=None if thickness is None else round(thickness),
            interval_um=None if interval is None else round(interval),
        ),
    )


class AddImages(Strict):
    """Add images no brain holds yet: to *brain* (made when new), into proposed brains, one brain
    per folder (``group="folder"``), or to the unsorted images. ``preview``: the window's
    counts only."""

    op: Literal["add"]
    paths: list[str]
    brain: str = ""
    group: Literal["folder", "unsorted"] | None = None
    preview: bool = False


class MoveImages(Strict):
    """Move *images* to brain *to* (made when new), then put its images in *order*."""

    op: Literal["move"]
    images: list[str]
    to: str
    order: list[str] | None = None


class Unsort(Strict):
    """Take *images* out of their brains into the unsorted images."""

    op: Literal["unsort"]
    images: list[str]


class Order(Strict):
    """Put brain *brain*'s images in the order *images* gives."""

    op: Literal["order"]
    brain: str
    images: list[str]


class Rename(Strict):
    """Call brain *brain* *to*."""

    op: Literal["rename"]
    brain: str
    to: str


class Merge(Strict):
    """Move every image of *brains* into brain *into*."""

    op: Literal["merge"]
    brains: list[str]
    into: str


class Remove(Strict):
    """Take *images* out of the project (the files stay where they are)."""

    op: Literal["remove"]
    images: list[str]


class AgentChanges(Strict):
    """An agent's settings to change; None leaves one as it is."""

    model: str | None = None
    effort: str | None = None


class AgentSettings(Strict):
    """Change agent *agent*'s model or effort (made when new)."""

    op: Literal["agent"]
    agent: str
    settings: AgentChanges


class Assign(Strict):
    """Give brain *brain* to agent *agent* (made when new), with its *model* and *effort*."""

    op: Literal["assign"]
    brain: str
    agent: str
    model: str | None = None
    effort: str | None = None


class Unassign(Strict):
    """Take brain *brain* off whichever agent registers it."""

    op: Literal["unassign"]
    brain: str


class RemoveAgent(Strict):
    """Drop agent *agent*; its brains are left on no agent."""

    op: Literal["remove_agent"]
    agent: str


class BrainFacts(Strict):
    """Change the facts of brain *brain*, or of each of *brains*, each brain checked as the file
    checks it; None gives a fact back to the project's."""

    op: Literal["facts"]
    brain: str = ""
    brains: list[str] | None = None
    facts: dict[BrainFact, JsonValue]


class ProjectSettings(Strict):
    """Change the project's settings, checked as the project file checks them."""

    op: Literal["settings"]
    settings: dict[ProjectSetting, JsonValue]


ImageEdit = AddImages | MoveImages | Unsort | Order | Rename | Merge | Remove
"""An edit of the brains' images."""
AgentEdit = Assign | Unassign | AgentSettings | RemoveAgent | BrainFacts | ProjectSettings
"""An edit of the agents, a brain's facts or the project's settings."""
ProjectEdit = Annotated[ImageEdit | AgentEdit, Field(discriminator="op")]
"""One edit of a project, as the window sends it and ``langslice project`` makes it."""
EDITS: TypeAdapter[ProjectEdit] = TypeAdapter(ProjectEdit)


def _brain(project: Project, name: str) -> str:
    if name not in project.brains:
        raise ValueError(f"The project has no brain {name}.")
    return name


def _ordered(project: Project, brain: str, images: list[str]) -> Project:
    held = project.brains[brain]
    wanted = [absolute_path(path) for path in images]
    if sorted(map(os.path.normcase, wanted)) != sorted(map(os.path.normcase, held.images)):
        raise ValueError(f"the order must list exactly brain {brain}'s images")
    brains = {**project.brains, brain: held.model_copy(update={"images": wanted})}
    return project.model_copy(update={"brains": brains})


def add_unsorted(project: Project, paths: list[str]) -> Project:
    """Add the images *paths* name that the project lacks to its unsorted images."""
    held = {os.path.normcase(path) for path in project.unsorted}
    new = [
        path
        for path in image_files(paths)
        if brain_of(project, path) is None and os.path.normcase(path) not in held
    ]
    return project.model_copy(update={"unsorted": [*project.unsorted, *new]})


def _added(project: Project, edit: AddImages) -> Project:
    if edit.group == "unsorted":
        return add_unsorted(project, edit.paths)
    if edit.group is None:
        return add_images(project, edit.paths, edit.brain)
    folders: dict[str, list[str]] = {}
    for image in image_files(edit.paths):
        folders.setdefault(str(grouped_as(image)[1]), []).append(image)
    names = [safe_name(Path(folder).name) for folder in folders]
    if doubled := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"Two folders map to {doubled[0]}. Add them separately and rename one.")
    for name, images in zip(names, folders.values(), strict=True):
        project = add_images(project, images, name)
    return project


def _agent(project: Project, agent: str, model: str | None, effort: str | None) -> Project:
    changes = AgentChanges(model=model, effort=effort).model_dump(exclude_none=True)
    updated = project.agents.get(agent, ProjectAgent()).model_copy(update=changes)
    return project.model_copy(update={"agents": {**project.agents, agent: updated}})


def applied(project: Project, edit: ProjectEdit) -> Project:
    """*project* with *edit* applied; ``ValueError`` for an edit that does not apply."""
    if isinstance(edit, ImageEdit):
        return _images_edited(project, edit)
    return _agents_edited(project, edit)


def _images_edited(project: Project, edit: ImageEdit) -> Project:
    match edit:
        case AddImages():
            return _added(project, edit)
        case MoveImages(images=images, to=to, order=order):
            moved = move_images(project, images, to)
            return moved if order is None else _ordered(moved, to, order)
        case Unsort(images=images):
            wanted = [absolute_path(p) for p in images if brain_of(project, p) is not None]
            return _with(
                project, _out(project, wanted), [*_without(project.unsorted, wanted), *wanted]
            )
        case Order(brain=brain, images=images):
            return _ordered(project, _brain(project, brain), images)
        case Rename(brain=old, to=new):
            if _brain(project, old) != new and new in project.brains:
                raise ValueError(f"a brain is already called {new}")
            brains = {(new if name == old else name): b for name, b in project.brains.items()}
            agents = {
                name: agent.model_copy(
                    update={"brains": [new if b == old else b for b in agent.brains]}
                )
                for name, agent in project.agents.items()
            }
            return project.model_copy(update={"brains": brains, "agents": agents})
        case Merge(brains=names, into=into):
            held = _brain(project, into)
            images = [
                path
                for name in names
                if name != held and name in project.brains
                for path in project.brains[name].images
            ]
            return move_images(project, images, into) if images else project
        case Remove(images=images):
            return _with(project, _out(project, images), _without(project.unsorted, images))


def _agents_edited(project: Project, edit: AgentEdit) -> Project:
    match edit:
        case Assign(brain=brain, agent=agent, model=model, effort=effort):
            return _agent(assign(project, _brain(project, brain), agent), agent, model, effort)
        case Unassign(brain=brain):
            return assign(project, _brain(project, brain), "")
        case AgentSettings(agent=agent, settings=settings):
            return _agent(project, agent, settings.model, settings.effort)
        case RemoveAgent(agent=agent):
            agents = {name: held for name, held in project.agents.items() if name != agent}
            return project.model_copy(update={"agents": agents})
        case BrainFacts(brain=brain, brains=brains, facts=facts):
            for name in [brain] if brains is None else brains:
                held = project.brains[_brain(project, name)]
                updated = ProjectBrain.model_validate({**held.model_dump(), **facts})
                project = project.model_copy(update={"brains": {**project.brains, name: updated}})
            return project
        case ProjectSettings(settings=settings):
            return Project.model_validate({**project.model_dump(), **settings})


def edited(project: Project, request: object) -> Project:
    """*project* with the edit *request* applied; ``ValueError`` (``ValidationError`` among them)
    for an edit that is malformed or does not apply."""
    return applied(project, EDITS.validate_python(request))
