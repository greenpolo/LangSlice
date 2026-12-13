"""A project: one experiment's brains, the agents that register them and the run settings.

A person makes a project in the LangSlice window, or their main agent does with
``langslice project FOLDER ...``. Both edit one file, ``langslice-project.json``
in the folder the person chose, and each sees the other's changes as the file
changes. The folder holds::

    langslice-project.json   the brains (each one's image files in section order),
                             the agents (the brains each registers), the run settings
    brains/<brain>/          each brain's registration: a job folder
    agents/<agent>/          each agent's own folder: scripts, scratch, launch prompts

Images are listed where they are, never copied or linked: a symbolic link needs
Developer Mode or administrator rights on Windows, a shortcut is not a file other
programs follow, and a hard link fails across drives and network shares. A lab
keeps its own folders (one per slide, one per scan session) and groups the files
into brains here.

A :class:`Project` is frozen: every edit is a function that returns a new one,
so a caller checks it (:func:`problems`) before writing it (:func:`write_project`).
The run settings reach the agents as instructions in their launch prompts, never
as switches that take a tool away.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field, ValidationError

from langslice.core.sections.discovery import IMAGE_EXTENSIONS, discover_slices, natural_key
from langslice.core.space import Plane
from langslice.job.settings.spec import (
    ALL_TASKS,
    DEFAULT_ATLAS,
    JobSpec,
    PositionSpec,
    Strict,
    Task,
)
from langslice.runtime.files import write_json_atomic

PROJECT_FILE = "langslice-project.json"
BRAINS_DIR = "brains"
AGENTS_DIR = "agents"
PROJECT_FORMAT = 1


class ProjectBrain(Strict):
    """One brain: its image files in section order, and what differs from the project."""

    images: list[str] = Field(default_factory=list)
    atlas: str | None = None
    plane: Plane | None = None
    thickness_um: float | None = None
    interval_um: float | None = None
    pixel_size_um: float | None = None
    notes: str = ""


class ProjectAgent(Strict):
    """One registration agent: the brains it registers, and the model and effort
    its launch asks for (empty: the main session's own)."""

    brains: list[str] = Field(default_factory=list)
    model: str = ""
    effort: str = ""


class ProjectRun(Strict):
    """What the agents are asked to do, given to them as instructions.

    ``tasks`` are the steps asked for (``position`` places, ``transform``
    aligns in plane, ``nonlinear`` warps); a step left out is said in the
    launch prompt with the person's reason. ``registration`` is a file to
    start from (QuickNII, VisuAlign, DeepSlice or LangSlice's own).
    ``instructions`` are the person's sentences to the agents, each given
    as written.
    """

    tasks: list[Task] = Field(default_factory=lambda: list(ALL_TASKS))
    registration: str = ""
    instructions: list[str] = Field(default_factory=list)
    notes: str = ""


class Project(Strict):
    """The project file's contents."""

    format: int = PROJECT_FORMAT
    name: str
    atlas: str = DEFAULT_ATLAS
    plane: Plane = "coronal"
    brains: dict[str, ProjectBrain] = Field(default_factory=dict)
    agents: dict[str, ProjectAgent] = Field(default_factory=dict)
    run: ProjectRun = Field(default_factory=ProjectRun)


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


def project_file(folder: str | os.PathLike[str]) -> Path:
    """The project file of the project in *folder*."""
    return Path(folder) / PROJECT_FILE


def brain_folder(folder: str | os.PathLike[str], brain: str) -> Path:
    """Where brain *brain* of the project in *folder* keeps its registration."""
    return Path(folder) / BRAINS_DIR / brain


def agent_folder(folder: str | os.PathLike[str], agent: str) -> Path:
    """Agent *agent*'s own folder in the project in *folder*."""
    return Path(folder) / AGENTS_DIR / agent


def read_project(folder: str | os.PathLike[str]) -> Project:
    """Read the project in *folder*.

    Raises
    ------
    FileNotFoundError
        When the folder holds no project file.
    ValueError
        When the file is not a project this LangSlice reads.
    """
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


def write_project(folder: str | os.PathLike[str], project: Project) -> Path:
    """Write *project* into *folder* in one step, so a reader never sees half of it."""
    path = project_file(folder)
    write_json_atomic(path, project.model_dump(mode="json"))
    return path


def new_project(folder: str | os.PathLike[str], name: str = "") -> Project:
    """Make a project in *folder* (made when missing), named *name* or after the folder.

    Raises
    ------
    FileExistsError
        When the folder already holds a project.
    """
    where = Path(folder).expanduser().resolve()
    if project_file(where).exists():
        raise FileExistsError(f"{where} already holds a LangSlice project")
    for part in (where / BRAINS_DIR, where / AGENTS_DIR):
        part.mkdir(parents=True, exist_ok=True)
    project = Project(name=name or where.name)
    write_project(where, project)
    return project


def image_files(paths: list[str]) -> list[str]:
    """The image files *paths* name: each file as given, each folder's images in
    natural order; absolute, each once, in the order given."""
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
    return _SECTION_NUMBER.sub("", Path(path).stem).strip(" _-.")


def safe_name(text: str) -> str:
    """*text* as a brain or agent name (:class:`Names`): unsafe characters as ``_``."""
    cleaned = _UNSAFE.sub("_", text).strip(" ._")[: NAMES.max_length]
    return cleaned or "brain"


def propose_brains(files: list[str]) -> dict[str, list[str]]:
    """Group image files into brains.

    A file's brain is its name without the section number at its end
    (``F38_BDA_s001.png`` is F38_BDA's). Files whose names carry no brain
    (``s001.tif``) take their folder's name. One name found in several
    folders is one brain filed by slide when its section numbers do not
    repeat, and one brain per folder when they do (``img_001.tif`` in every
    brain's folder): within a brain, a section number is used once.

    Parameters
    ----------
    files
        Image files, absolute.

    Returns
    -------
    dict
        Brain name to its files in natural order, the brains in natural order.
    """
    by_key: dict[str, list[str]] = {}
    for path in files:
        key = _stem_key(path) or Path(path).parent.name
        by_key.setdefault(key, []).append(path)
    groups: dict[str, list[str]] = {}
    for key, members in by_key.items():
        folders = {Path(path).parent for path in members}
        numbers = Counter(_section_number(path) for path in members)
        repeated = any(count > 1 for number, count in numbers.items() if number is not None)
        if len(folders) > 1 and repeated:
            for path in members:
                parent = Path(path).parent.name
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
    """Add the images *paths* name (files or folders) that no brain holds yet.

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
    return project.model_copy(update={"brains": brains})


def _without_empty(project: Project, brains: dict[str, ProjectBrain]) -> Project:
    kept = {name: brain for name, brain in brains.items() if brain.images}
    agents = {
        name: agent.model_copy(update={"brains": [b for b in agent.brains if b in kept]})
        for name, agent in project.agents.items()
    }
    return project.model_copy(update={"brains": kept, "agents": agents})


def move_images(project: Project, images: list[str], to: str) -> Project:
    """Move *images* to brain *to* (made when new), after its images; a brain
    left without images is dropped, from its agent too."""
    wanted = [os.path.abspath(path) for path in images]
    keys = {os.path.normcase(path) for path in wanted}
    brains = {
        name: brain.model_copy(
            update={"images": [p for p in brain.images if os.path.normcase(p) not in keys]}
        )
        for name, brain in project.brains.items()
    }
    held = brains.get(to, ProjectBrain())
    brains[to] = held.model_copy(update={"images": [*held.images, *wanted]})
    return _without_empty(project, brains)


def order_images(project: Project, brain: str, images: list[str]) -> Project:
    """Put brain *brain*'s images in the order *images* gives (the same files).

    Raises
    ------
    KeyError
        When the project has no such brain.
    ValueError
        When *images* is not exactly the brain's images.
    """
    held = project.brains[brain]
    wanted = [os.path.abspath(path) for path in images]
    if sorted(map(os.path.normcase, wanted)) != sorted(map(os.path.normcase, held.images)):
        raise ValueError(f"the order must list exactly brain {brain}'s images")
    brains = {**project.brains, brain: held.model_copy(update={"images": wanted})}
    return project.model_copy(update={"brains": brains})


def rename_brain(project: Project, old: str, new: str) -> Project:
    """Call brain *old* *new*, on its agent too.

    Raises
    ------
    KeyError
        When the project has no brain *old*.
    ValueError
        When a brain is already called *new*.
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
    empty when nothing does."""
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


def brain_spec(folder: str | os.PathLike[str], project: Project, brain: str) -> JobSpec:
    """The job settings of brain *brain* of the project in *folder*.

    The brain's folder is both its job folder and its image folder: its
    images are the files it lists (:func:`section_ids`), wherever they are,
    so the job stays the brain's however the files are filed. The steps
    asked for are the project's.

    Raises
    ------
    KeyError
        When the project has no such brain.
    """
    held = project.brains[brain]
    where = str(brain_folder(Path(folder).resolve(), brain))
    position = PositionSpec(
        thickness_um=None if held.thickness_um is None else round(held.thickness_um),
        interval_um=None if held.interval_um is None else round(held.interval_um),
    )
    inputs = {} if held.pixel_size_um is None else {"pixel_size_um": held.pixel_size_um}
    return JobSpec(
        image_folder=where,
        images=section_ids(held),
        job_dir=where,
        atlas=held.atlas or project.atlas,
        plane=held.plane or project.plane,
        tasks=list(project.run.tasks),
        position=position,
        inputs=inputs,
    )
