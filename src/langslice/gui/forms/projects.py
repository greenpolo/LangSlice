"""The window's edits of a project, and the choices its Start page offers.

Every change the person makes on the Start page is POSTed as one edit
(``{"op": ..., ...}``) and applied with :mod:`langslice.job.project`'s
functions to the project as its file holds it at that moment
(:meth:`langslice.gui.watch.projects.ProjectWatch.write`), so an edit the main
agent made a moment earlier is kept. An edit is refused (:class:`EditError`,
its sentence for the person) when its fields are not what the op takes, when a
project function refuses it, or when it would add a problem
(:func:`langslice.job.project.problems`) the project did not have.

``choices`` gives the page the atlases BrainGlobe describes, the planes, the
steps a run can be asked for, with their people's labels, and the engines the
Advanced part lists.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langslice.core.atlas.details import descriptions
from langslice.core.space import PLANES
from langslice.gui import labels
from langslice.job import project as projects
from langslice.job.project import BRAIN_FACTS, PROJECT_SETTINGS, Project
from langslice.job.settings.spec import ALL_TASKS, DEFAULT_ATLAS

SPECIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Mouse", ("mouse",)),
    ("Rat", ("_rat_",)),
)


@dataclass(frozen=True)
class Engine:
    """An engine the Start page's Advanced part lists: turning it off adds
    :attr:`line` to the instructions the agents are given."""

    name: str
    about: str

    @property
    def line(self) -> str:
        return f"Do not use {self.name} in this project."


ENGINES: tuple[Engine, ...] = (
    Engine("Elastix", "affine fits and B-spline warps"),
    Engine("FireANTs", "affine fits and SyN warps"),
    Engine("SPOmiAlign", "feature-matched transforms and warps"),
    Engine("STalign", "plane search, 3-D-to-slice fits and LDDMM warps"),
    Engine("emlddmm", "plane search and a joint 3-D warp of the stack"),
    Engine("DeepSlice", "positions, angles and transforms from a trained network"),
)


class EditError(Exception):
    """An edit the window refuses, with its sentence for the person."""


def species(name: str) -> str:
    """The group atlas *name* is listed under: Mouse, Rat or Other."""
    for group, words in SPECIES:
        if any(word in name for word in words):
            return group
    return "Other"


def choices() -> dict[str, Any]:
    """The Start page's choices (``GET projects/choices``)."""
    atlases = [
        {"name": name, "about": about, "species": species(name)}
        for name, about in sorted(descriptions().items())
    ]
    if not any(atlas["name"] == DEFAULT_ATLAS for atlas in atlases):
        atlases.insert(0, {"name": DEFAULT_ATLAS, "about": "", "species": species(DEFAULT_ATLAS)})
    return {
        "atlases": atlases,
        "default_atlas": DEFAULT_ATLAS,
        "planes": list(PLANES),
        "tasks": [
            {"name": task, "label": labels.TASK_LABELS[task], "about": labels.TASK_ABOUT[task]}
            for task in ALL_TASKS
        ],
        "engines": [
            {"name": engine.name, "about": engine.about, "line": engine.line} for engine in ENGINES
        ],
    }


def _text(fields: dict[str, Any], key: str) -> str:
    value = fields.get(key)
    if not isinstance(value, str) or not value:
        raise EditError(f"The edit needs {key} as a text.")
    return value


def _texts(fields: dict[str, Any], key: str) -> list[str]:
    value = fields.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise EditError(f"The edit needs {key} as a list of texts.")
    return list(value)


def _picked(fields: dict[str, Any], key: str, allowed: tuple[str, ...]) -> dict[str, object]:
    value = fields.get(key)
    if not isinstance(value, dict) or not set(value) <= set(allowed):
        raise EditError(f"The edit's {key} may only name {', '.join(allowed)}.")
    return {str(k): v for k, v in value.items()}


def _brain(project: Project, fields: dict[str, Any], key: str = "brain") -> str:
    name = _text(fields, key)
    if name not in project.brains:
        raise EditError(f"The project has no brain {name}.")
    return name


def _add(project: Project, fields: dict[str, Any]) -> Project:
    paths = _texts(fields, "paths")
    if fields.get("group") == "unsorted":
        return projects.add_unsorted(project, paths)
    if fields.get("group") == "folder":
        folders: dict[Path, list[str]] = {}
        for image in projects.image_files(paths):
            folders.setdefault(Path(image).parent, []).append(image)
        names: set[str] = set()
        for folder, images in folders.items():
            name = projects.safe_name(folder.name)
            if name in names:
                raise EditError(f"Two folders map to {name}. Add them separately and rename one.")
            names.add(name)
            project = projects.add_images(project, images, name)
        return project
    brain = fields.get("brain") or ""
    if not isinstance(brain, str):
        raise EditError("The edit's brain must be a text.")
    return projects.add_images(project, paths, brain)


def preview_add(project: Project, fields: dict[str, object]) -> dict[str, int]:
    """Count new images by destination using the same checks as the eventual edit."""
    proposed = edit({**fields, "op": "add"})(project)
    counts = {}
    for name, brain in proposed.brains.items():
        held = project.brains.get(name)
        added = len(brain.images) - (len(held.images) if held else 0)
        if added:
            counts[name] = added
    return counts


def _move(project: Project, fields: dict[str, Any]) -> Project:
    target = _text(fields, "to")
    images = _texts(fields, "images")
    _held(project, images)
    moved = projects.move_images(project, images, target)
    if "order" in fields:
        return projects.order_images(moved, target, _texts(fields, "order"))
    return moved


def _held(project: Project, images: list[str]) -> None:
    held = {path for brain in project.brains.values() for path in brain.images}
    if not held.union(project.unsorted).issuperset(images):
        raise EditError("The selection has changed. Select the images again.")


def _unsort(project: Project, fields: dict[str, Any]) -> Project:
    images = _texts(fields, "images")
    _held(project, images)
    return projects.unsort_images(project, images)


def _order(project: Project, fields: dict[str, Any]) -> Project:
    return projects.order_images(project, _brain(project, fields), _texts(fields, "images"))


def _rename(project: Project, fields: dict[str, Any]) -> Project:
    return projects.rename_brain(project, _brain(project, fields), _text(fields, "to"))


def _merge(project: Project, fields: dict[str, Any]) -> Project:
    into = _brain(project, fields, "into")
    images = [
        path
        for name in _texts(fields, "brains")
        if name != into and name in project.brains
        for path in project.brains[name].images
    ]
    return projects.move_images(project, images, into) if images else project


def _split(project: Project, fields: dict[str, Any]) -> Project:
    brain = _brain(project, fields)
    held = project.brains[brain].images
    start = _text(fields, "from")
    if start not in held:
        raise EditError(f"Brain {brain} has no image {start}.")
    to = _text(fields, "to")
    if to in project.brains:
        raise EditError(f"A brain is already called {to}.")
    return projects.move_images(project, held[held.index(start) :], to)


def _remove(project: Project, fields: dict[str, Any]) -> Project:
    return projects.remove_images(project, _texts(fields, "images"))


def _assign(project: Project, fields: dict[str, Any]) -> Project:
    return projects.assign(project, _brain(project, fields), _text(fields, "agent"))


def _unassign(project: Project, fields: dict[str, Any]) -> Project:
    return projects.unassign(project, _brain(project, fields))


def _agent(project: Project, fields: dict[str, Any]) -> Project:
    settings = _picked(fields, "settings", ("model", "effort"))
    return projects.set_agent(project, _text(fields, "agent"), **settings)


def _remove_agent(project: Project, fields: dict[str, Any]) -> Project:
    return projects.remove_agent(project, _text(fields, "agent"))


def _facts(project: Project, fields: dict[str, Any]) -> Project:
    facts = _picked(fields, "facts", BRAIN_FACTS)
    names = _texts(fields, "brains") if "brains" in fields else [_brain(project, fields)]
    for name in names:
        if name not in project.brains:
            raise EditError(f"The project has no brain {name}.")
        project = projects.set_brain(project, name, **facts)
    return project


def _settings(project: Project, fields: dict[str, Any]) -> Project:
    return projects.set_project(project, **_picked(fields, "settings", PROJECT_SETTINGS))


EDITS: dict[str, Callable[[Project, dict[str, Any]], Project]] = {
    "add": _add,
    "move": _move,
    "unsort": _unsort,
    "order": _order,
    "rename": _rename,
    "merge": _merge,
    "split": _split,
    "remove": _remove,
    "assign": _assign,
    "unassign": _unassign,
    "agent": _agent,
    "remove_agent": _remove_agent,
    "facts": _facts,
    "settings": _settings,
}


def edit(request: object) -> Callable[[Project], Project]:
    """The change *request* (the POSTed body) asks for, as a function of the
    project it applies to.

    Raises
    ------
    EditError
        When the request names no edit the window makes.
    """
    if not isinstance(request, dict):
        raise EditError("An edit is a JSON object.")
    fields: dict[str, Any] = {str(k): v for k, v in request.items()}
    op = EDITS.get(str(fields.get("op")))
    if op is None:
        raise EditError(f"The window makes no edit {fields.get('op')!r}.")

    def apply(project: Project) -> Project:
        try:
            edited = op(project, fields)
        except (KeyError, ValueError) as exc:
            raise EditError(str(exc).strip("'\"")) from exc
        before = set(projects.problems(project))
        added = [problem for problem in projects.problems(edited) if problem not in before]
        if added:
            raise EditError(added[0][0].upper() + added[0][1:] + ".")
        return edited

    return apply
