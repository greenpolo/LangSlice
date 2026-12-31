"""The window's edits of a project, and the choices its Setup page offers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from langslice.core.atlas.details import descriptions
from langslice.core.space import PLANES
from langslice.gui import labels
from langslice.job import project as projects
from langslice.job.project import EDITS, MoveImages, Project, Unsort
from langslice.job.settings.spec import ALL_TASKS, DEFAULT_ATLAS

SPECIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Mouse", ("mouse",)),
    ("Rat", ("_rat_",)),
)


@dataclass(frozen=True)
class Engine:
    """An engine the Setup page lists: turning it off adds :attr:`line` to the instructions.

    *off_line* is the line when it is not ``Do not use <name> in this project.``"""

    name: str
    about: str
    off_line: str = ""

    @property
    def line(self) -> str:
        return self.off_line or f"Do not use {self.name} in this project."


ENGINES: tuple[Engine, ...] = (
    Engine(
        "Position and angle search",
        "lets the agent run GPU search code for each section's position and cutting angles; "
        "off, the agent places every position and angle by eye",
        projects.SEARCH_OFF,
    ),
    Engine("Elastix", "affine fits and B-spline warps"),
    Engine("FireANTs", "affine fits and SyN warps"),
    Engine("SPOmiAlign", "feature-matched transforms and warps"),
    Engine("DeepSlice", "positions, angles and transforms from a trained network"),
)


class EditError(ValueError):
    """An edit the window refuses, with its sentence for the person."""


def species(name: str) -> str:
    """The group atlas *name* is listed under: Mouse, Rat or Other."""
    for group, words in SPECIES:
        if any(word in name for word in words):
            return group
    return "Other"


def choices() -> dict[str, Any]:
    """The Setup page's choices (``GET projects/choices``)."""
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


def _held(project: Project, images: list[str]) -> None:
    held = {path for brain in project.brains.values() for path in brain.images}
    if not held.union(project.unsorted).issuperset(images):
        raise EditError("The selection has changed. Select the images again.")


def _said(exc: ValidationError) -> str:
    for problem in exc.errors():
        if problem["type"] == "union_tag_invalid":
            return f"The window makes no edit {problem['input'].get('op')!r}."
    return f"The edit is not one the window makes: {exc.errors()[0]['msg']}."


def edit(request: object) -> Callable[[Project], Project]:
    """The change *request* asks for (a :data:`~langslice.job.project.ProjectEdit`), as a
    function of the project; ``EditError`` for an edit it does not make."""
    try:
        change = EDITS.validate_python(request)
    except ValidationError as exc:
        raise EditError(_said(exc)) from None

    def apply(project: Project) -> Project:
        if isinstance(change, MoveImages | Unsort):
            _held(project, change.images)
        try:
            edited = projects.applied(project, change)
        except (KeyError, ValueError) as exc:
            raise EditError(str(exc).strip("'\"")) from exc
        before = set(projects.problems(project))
        added = [problem for problem in projects.problems(edited) if problem not in before]
        if added:
            raise EditError(added[0][0].upper() + added[0][1:] + ".")
        return edited

    return apply
