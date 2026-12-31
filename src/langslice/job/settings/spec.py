"""The job spec: one validated settings model for every LangSlice door."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal, cast, get_args

from pydantic import (
    AllowInfNan,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    StrictBool,
    Tag,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic import Strict as StrictValue
from typing_extensions import TypedDict, Unpack

from langslice.core.atlas.regions import UNSIDED_PLANE, split_side
from langslice.core.sections.cells import cell_channels
from langslice.core.space import Plane, as_plane
from langslice.core.stack.affine import StoredAffine
from langslice.core.workspace import ImageSettings

Task = Literal["position", "transform", "nonlinear"]
RETIRED_SETTINGS = frozenset(
    {"model", "reasoning", "debrief", "preprocess", "nonlinear", "transform", "force_view"}
    | {"image_resolution"}
)
"""Settings an older ``job.json`` may hold that no longer exist, read past."""
RETIRED_TASK_SETTINGS: dict[str, frozenset[str]] = {"position": frozenset({"playbook", "notes"})}
ALL_TASKS: tuple[Task, ...] = get_args(Task)
DEFAULT_ATLAS = "allen_mouse_25um"
NO_TRANSFORM = "A written affine transform is required: give the section a transform first"
NO_TRANSFORM_LINEAR_OFF = (
    "A written affine transform is required, and Linear is off for this job, so nothing here "
    "writes one. Supply the in-plane transforms with the job (inputs.transforms), or switch "
    "Linear on (task transform) and write the section's transform first."
)
AFFINE_NUMBERS = 6
REGISTRATION_SUPPLIES = ("positions", "transforms", "angles", "orientation")
"""The inputs a registration file supplies for every section."""

Finite = Annotated[float, StrictValue(), AllowInfNan(allow_inf_nan=False)]
Micrometres = Annotated[float, StrictValue(), AllowInfNan(allow_inf_nan=False), Field(gt=0)]


def absolute_path(path: str | os.PathLike[str]) -> str:
    """*path* made absolute and normalized, ``~`` expanded."""
    return os.path.normpath(Path(path).expanduser().absolute())


class Strict(BaseModel):
    """What every model of the settings shares: no unknown key, no change after it is made, and
    a value of the type it is declared as."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PositionSpec(Strict):
    """The cutting protocol, in microns: known ``thickness_um`` and ``interval_um`` (the
    spacing of the initial positions; omitted, they spread over the atlas) and the first
    section's initial ``start_mm`` (omitted: the stack is centred in the atlas)."""

    thickness_um: Annotated[int | None, Field(gt=0)] = None
    interval_um: Annotated[int | None, Field(gt=0)] = None
    start_mm: int | float | None = None

    @field_validator("start_mm")
    @classmethod
    def _finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("start_mm must be a number of atlas millimetres or null")
        return value


class Angles(Strict):
    """Cutting angles in degrees; a part left out is 0."""

    pitch: Finite = 0.0
    yaw: Finite = 0.0


def _turn(value: object) -> object:
    if isinstance(value, int | float) and not isinstance(value, bool) and value % 1 == 0:
        return int(value) % 360
    return value


class Orientation(Strict):
    """A host's orientation of one section; a part left out stays as it is."""

    flip: StrictBool | None = None
    rotation_deg: Annotated[Literal[0, 90, 180, 270] | None, BeforeValidator(_turn)] = None


def _affine(value: object) -> object:
    """Six numbers ``[a, b, tx, c, d, ty]`` as an interactive transform record; a record's
    ``mirrored``, which older hosts wrote and the numbers already say, is left out."""
    if isinstance(value, Mapping):
        held = cast("Mapping[str, object]", value)
        return {key: entry for key, entry in held.items() if key != "mirrored"}
    if not isinstance(value, list | tuple):
        return value
    given = cast("Sequence[object]", value)
    numbers = [
        float(n)
        for n in given
        if isinstance(n, int | float) and not isinstance(n, bool) and math.isfinite(n)
    ]
    if len(numbers) != AFFINE_NUMBERS or len(given) != AFFINE_NUMBERS:
        raise ValueError("a transform is six finite numbers [a, b, tx, c, d, ty] or a record")
    return {"kind": "interactive", "params": numbers}


def _region_entry(value: object) -> object:
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if isinstance(value, str):
        split_side(value)
    return value


def _no_angles(value: object) -> object:
    return None if isinstance(value, Mapping) and not value else value


def _angles_form(value: object) -> str:
    entries = cast("Mapping[object, object]", value).values() if isinstance(value, Mapping) else ()
    return "sections" if any(isinstance(item, Mapping | Angles) for item in entries) else "stack"


StackAngles = Annotated[
    Annotated[Angles, Tag("stack")] | Annotated[dict[str, Angles], Tag("sections")],
    Discriminator(_angles_form),
]
"""Cutting angles for the whole stack, or each section's own; an empty mapping is none."""
Affine = Annotated[StoredAffine, BeforeValidator(_affine)]
RegionEntry = Annotated[str, BeforeValidator(_region_entry)]


class Inputs(BaseModel):
    """What a host already knows per section, checked once as it enters; each is a starting
    point the agent may change, and a key not given is left out of ``job.json``. ``order``
    (filenames; the rest follow), ``positions`` (atlas mm), ``angles`` (``{pitch, yaw}`` for
    the stack or per filename), ``orientation``, ``transforms`` (``[a, b, tx, c, d, ty]`` on
    the oriented section, or a record), ``damaged`` (notes, which exclude nothing),
    ``damaged_regions`` (as mark_damage takes them), ``pixel_size_um`` (one number or per
    filename; default: the file's tags), ``channel_names`` and ``cells`` (cell maps)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order: list[str] | None = None
    positions: dict[str, Finite] | None = None
    angles: Annotated[StackAngles | None, BeforeValidator(_no_angles)] = None
    orientation: dict[str, Orientation] | None = None
    transforms: dict[str, Affine] | None = None
    damaged: dict[str, str] | None = None
    damaged_regions: dict[str, list[RegionEntry]] | None = None
    pixel_size_um: Micrometres | dict[str, Micrometres] | None = None
    channel_names: list[str] | None = None
    cells: list[dict[str, JsonValue]] | None = None

    @field_validator("cells", mode="after")
    @classmethod
    def _cells_read(cls, value: list[dict[str, JsonValue]] | None) -> object:
        cell_channels(value)
        return value

    def stack_angles(self) -> Angles | None:
        """The stack-wide cutting angles, when given in that form."""
        return self.angles if isinstance(self.angles, Angles) else None

    def section_angles(self) -> dict[str, Angles]:
        """Each section's own cutting angles, when given in that form."""
        return self.angles if isinstance(self.angles, dict) else {}

    def pixel_sizes(self) -> tuple[float | None, dict[str, float]]:
        """``(stack, per_section)`` micrometres per pixel."""
        if isinstance(self.pixel_size_um, dict):
            return None, dict(self.pixel_size_um)
        return self.pixel_size_um, {}

    def named(self, key: str) -> set[str]:
        """The section filenames ``inputs.<key>`` names (a list, or a mapping's keys)."""
        return set(cast("Sequence[str] | Mapping[str, object] | None", getattr(self, key)) or ())

    def to_json(self) -> dict[str, JsonValue]:
        """The inputs as ``job.json`` holds them: the given keys only."""
        return cast("dict[str, JsonValue]", self.model_dump(mode="json", exclude_none=True))


class SpecSettings(TypedDict, total=False):
    """:meth:`JobSpec.make`'s settings: :class:`JobSpec` fields, and the inputs ``positions``,
    ``transforms``, ``angles``, ``orientation`` and ``pixel_size_um`` named on their own."""

    tasks: Sequence[Task] | None
    job_dir: str | os.PathLike[str] | None
    atlas: str
    plane: Plane
    facts: Sequence[str]
    images: Mapping[str, str]
    position: PositionSpec
    resume: bool
    inputs: Mapping[str, object] | Inputs
    positions: Mapping[str, float]
    transforms: Mapping[str, object]
    angles: Mapping[str, object]
    orientation: Mapping[str, Mapping[str, object]]
    pixel_size_um: float | Mapping[str, float]


class JobSpec(Strict):
    """The settings of one registration job, the same on every door: the ``image_folder``,
    ``images`` (section name to file, in order; empty: every image in the folder), ``tasks``,
    the BrainGlobe ``atlas`` and slicing ``plane``, ``facts`` passed to the agent verbatim,
    ``inputs``, ``job_dir`` (instead of ``<image_folder>/langslice``), the cutting protocol
    (``position``) and ``resume`` (False starts over)."""

    image_folder: str
    images: dict[str, str] = Field(default_factory=dict[str, str])
    tasks: list[Task] = Field(default_factory=lambda: list(ALL_TASKS))
    atlas: str = DEFAULT_ATLAS
    plane: Plane = "coronal"
    facts: list[str] = Field(default_factory=list[str])
    inputs: Inputs = Field(default_factory=Inputs)
    job_dir: str | None = None
    position: PositionSpec = Field(default_factory=PositionSpec)
    resume: bool = True

    @model_validator(mode="after")
    def _sided(self) -> JobSpec:
        if self.plane != UNSIDED_PLANE:
            return self
        for name, regions in (self.inputs.damaged_regions or {}).items():
            if any(split_side(entry)[1] is not None for entry in regions):
                raise ValueError(
                    f"inputs.damaged_regions[{name!r}]: a sagittal section lies within one "
                    "hemisphere, so a region cannot be limited to one side"
                )
        return self

    def has(self, task: str) -> bool:
        """Whether *task* is asked of this run. A task left out is said in the job statement."""
        return task in self.tasks

    def image_settings(self) -> ImageSettings:
        """The settings of this job the core reads."""
        stack_um, file_um = self.inputs.pixel_sizes()
        names = self.inputs.channel_names
        return ImageSettings(
            atlas=self.atlas,
            plane=as_plane(self.plane),
            stack_pixel_size_um=stack_um,
            file_pixel_sizes_um=file_um,
            channel_names=None if names is None else tuple(names),
            missing_transform=NO_TRANSFORM if self.has("transform") else NO_TRANSFORM_LINEAR_OFF,
            cell_channels=cell_channels(self.inputs.cells),
        )

    @property
    def thickness_mm(self) -> float | None:
        value = self.position.thickness_um
        return None if value is None else value / 1000.0

    @property
    def interval_mm(self) -> float | None:
        value = self.position.interval_um
        return None if value is None else value / 1000.0

    @property
    def start_mm(self) -> float | None:
        """The first section's initial position (``position.start_mm``)."""
        value = self.position.start_mm
        return None if value is None else float(value)

    def to_dict(self) -> dict[str, JsonValue]:
        """The spec as ``job.json`` holds it: JSON values, settings never given left out."""
        return cast("dict[str, JsonValue]", self.model_dump(mode="json", exclude_none=True))

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> JobSpec:
        """Rebuild from :meth:`to_dict` output, reading past retired settings; ``ValueError``
        names each problem in a sentence."""
        kept = {key: value for key, value in data.items() if key not in RETIRED_SETTINGS}
        for task, retired in RETIRED_TASK_SETTINGS.items():
            if isinstance(held := kept.get(task), dict):
                task_settings = cast("dict[str, object]", held)
                kept[task] = {k: v for k, v in task_settings.items() if k not in retired}
        try:
            return cls.model_validate(kept)
        except ValidationError as exc:
            raise ValueError(said_problems(exc, "job setting")) from None

    def with_changes(
        self, *, inputs: Mapping[str, object] | None = None, **updates: object
    ) -> JobSpec:
        """A spec like this one with *updates* and *inputs*, checked as a new spec is."""
        changed = updates if inputs is None else {**updates, "inputs": inputs}
        return self.from_dict({**self.to_dict(), **changed})

    @classmethod
    def make(
        cls,
        image_folder: str | os.PathLike[str],
        *,
        registration: bool = False,
        **settings: Unpack[SpecSettings],
    ) -> JobSpec:
        """The spec of a new job, the one way every door makes it (``ValueError``). With
        *registration* a linear registration will be imported, so inputs that place sections
        are refused; *tasks* None takes :func:`default_tasks`. A folder of slides with no
        ``images`` lists each slide's sections converted into the job folder."""
        folder = absolute_path(image_folder)
        job_dir = settings.pop("job_dir", None)
        tasks = settings.pop("tasks", None)
        named = {
            "positions": settings.pop("positions", None),
            "transforms": settings.pop("transforms", None),
            "angles": settings.pop("angles", None),
            "orientation": settings.pop("orientation", None),
            "pixel_size_um": settings.pop("pixel_size_um", None),
        }
        held = settings.pop("inputs", None)
        given = held.to_json() if isinstance(held, Inputs) else dict(held or {})
        supplied = read_inputs({**given, **{k: v for k, v in named.items() if v is not None}})
        if not settings.get("images") and Path(folder).is_dir():
            from langslice.job.converting import folder_images

            if listed := folder_images(folder, job_dir):
                settings["images"] = listed
        if registration and (clashes := [k for k in REGISTRATION_SUPPLIES if getattr(supplied, k)]):
            raise ValueError(
                "A registration file supplies every section's position, cutting angles, "
                f"orientation and transform; it cannot be combined with {clashes}"
            )
        if tasks is None:
            names = settings.get("images")
            tasks = default_tasks(folder, supplied, registration=registration, names=names)
        made: dict[str, object] = {
            **settings,
            "image_folder": folder,
            "tasks": list(tasks),
            "inputs": supplied.to_json(),
        }
        if job_dir is not None:
            made["job_dir"] = absolute_path(job_dir)
        return cls.from_dict(made)


def said_problems(exc: ValidationError, what: str, within: str = "") -> str:
    """A settings model's *exc* in sentences: the unknown keys (named as *what*), then each
    other problem with where it is (under *within*)."""
    problems = exc.errors()
    unknown = sorted(
        within + ".".join(str(part) for part in problem["loc"])
        for problem in problems
        if problem["type"] == "extra_forbidden"
    )
    said = [f"Unknown {what}(s) {unknown}"] if unknown else []
    for problem in problems:
        if problem["type"] != "extra_forbidden":
            place = within + ".".join(str(part) for part in problem["loc"])
            text = problem["msg"].removeprefix("Value error, ")
            said.append(f"{place}: {text}" if place else text)
    return "; ".join(said)


def read_inputs(inputs: Mapping[str, object] | None) -> Inputs:
    """*inputs* checked as :class:`Inputs`; ``ValueError`` names each wrong entry."""
    try:
        return Inputs.model_validate(dict(inputs or {}))
    except ValidationError as exc:
        raise ValueError(said_problems(exc, "inputs key", "inputs.")) from None


def default_tasks(
    image_folder: str | os.PathLike[str],
    inputs: Inputs,
    *,
    registration: bool = False,
    names: Mapping[str, str] | None = None,
) -> list[Task]:
    """Every task unless the inputs settle it: ``position`` is off when ``inputs.positions``
    names every section, ``transform`` when ``inputs.transforms`` does; a *registration* leaves
    only ``nonlinear``. *names* are the job's listed section images, when it lists them."""
    if registration:
        return ["nonlinear"]
    sections: set[str] = set(names or {})
    if not sections and Path(image_folder).is_dir():
        from langslice.core.sections.discovery import discover_slices

        sections = {Path(path).name for path in discover_slices(os.fspath(image_folder))}
    settled = {
        "position": bool(sections) and sections <= inputs.named("positions"),
        "transform": bool(sections) and sections <= inputs.named("transforms"),
    }
    return [task for task in ALL_TASKS if not settled.get(task)]
