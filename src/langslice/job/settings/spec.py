"""The job spec: one validated settings model for every LangSlice door."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, Literal, cast, get_args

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

from langslice.core.atlas.regions import UNSIDED_PLANE, split_side
from langslice.core.sections.cells import cell_channels
from langslice.core.space import Plane, as_plane
from langslice.core.stack.affine import StoredAffine
from langslice.core.workspace import ImageSettings

Task = Literal["position", "transform", "nonlinear"]
ImageResolution = Literal["low", "medium", "high", "auto"]
RETIRED_SETTINGS = frozenset(
    {"model", "reasoning", "debrief", "preprocess", "nonlinear", "transform", "force_view"}
)
"""Settings an older ``job.json`` may hold that no longer exist: the built-in agent's, the
choice of an enhanced opening image, the nonlinear and transform tasks' settings and the
change tools' forced pictures."""
RETIRED_TASK_SETTINGS: dict[str, frozenset[str]] = {"position": frozenset({"playbook", "notes"})}
"""Settings of a task an older ``job.json`` may hold that no longer exist: the positioning
playbook and its notes."""

ALL_TASKS: tuple[Task, ...] = get_args(Task)

DEFAULT_ATLAS = "allen_mouse_25um"

NO_TRANSFORM = "A written affine transform is required: give the section a transform first"


NO_TRANSFORM_LINEAR_OFF = (
    "A written affine transform is required, and Linear is off for this job, "
    "so nothing here writes one. Supply the in-plane transforms with the job "
    "(inputs.transforms), or "
    "switch Linear on (task transform) and write the section's transform first."
)
"""What a fit says of a section with no written transform when Linear is off."""

AFFINE_NUMBERS = 6
"""A transform given as numbers is ``[a, b, tx, c, d, ty]``."""

Finite = Annotated[float, StrictValue(), AllowInfNan(False)]
Micrometres = Annotated[float, StrictValue(), AllowInfNan(False), Field(gt=0)]


class Strict(BaseModel):
    """What every model of the settings shares: no unknown key, no change
    after it is made, and a value of the type it is declared as."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PositionSpec(Strict):
    """Settings of the ``position`` task; the cutting protocol rides along."""

    thickness_um: Annotated[
        int | None,
        Field(gt=0, description="Known section thickness in microns; omit if unknown"),
    ] = None
    interval_um: Annotated[
        int | None,
        Field(
            gt=0,
            description="Known section interval in microns: the spacing of the "
            "sections' initial positions; omit to spread them over the atlas",
        ),
    ] = None
    start_mm: Annotated[
        int | float | None,
        Field(
            description="The first section's initial atlas position in mm; omit to "
            "centre the stack in the atlas"
        ),
    ] = None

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


def _is_none(value: object) -> bool:
    return value is None


def _turn(value: object) -> object:
    if isinstance(value, int | float) and not isinstance(value, bool) and value % 1 == 0:
        return int(value) % 360
    return value


class Orientation(Strict):
    """A host's orientation of one section; a part left out stays as it is."""

    flip: StrictBool | None = Field(default=None, exclude_if=_is_none)
    rotation_deg: Annotated[Literal[0, 90, 180, 270] | None, BeforeValidator(_turn)] = Field(
        default=None, exclude_if=_is_none
    )


def _affine(value: object) -> object:
    """Six numbers ``[a, b, tx, c, d, ty]`` as an interactive transform record; a record's
    ``mirrored``, which older hosts wrote and the numbers already say, is left out."""
    if isinstance(value, Mapping):
        held = cast("Mapping[str, object]", value)
        return {key: entry for key, entry in held.items() if key != "mirrored"}
    if not isinstance(value, list | tuple):
        return value
    numbers = [
        float(n)
        for n in cast("Sequence[object]", value)
        if isinstance(n, int | float) and not isinstance(n, bool) and math.isfinite(n)
    ]
    if len(numbers) != AFFINE_NUMBERS or len(cast("Sequence[object]", value)) != AFFINE_NUMBERS:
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
    if isinstance(value, Mapping):
        entries = cast("Mapping[object, object]", value).values()
        if any(isinstance(item, Mapping | Angles) for item in entries):
            return "sections"
    return "stack"


StackAngles = Annotated[
    Annotated[Angles, Tag("stack")] | Annotated[dict[str, Angles], Tag("sections")],
    Discriminator(_angles_form),
]
"""Cutting angles for the whole stack, or each section's own; an empty mapping is none."""
Affine = Annotated[StoredAffine, BeforeValidator(_affine)]
RegionEntry = Annotated[str, BeforeValidator(_region_entry)]
CellsEntry = dict[str, JsonValue]


def _given(description: str) -> Any:
    """A key of :class:`Inputs`: None, and left out of ``job.json``, when not given."""
    return Field(default=None, exclude_if=_is_none, description=description)


class Inputs(BaseModel):
    """What a host already knows per section (``JobSpec.inputs``), checked once as it enters.

    A supplied answer is a starting point the agent may change."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order: list[str] | None = _given(
        "Host-supplied order: a list of filenames; sections it does not name follow"
    )
    positions: dict[str, Finite] | None = _given(
        "Host-supplied positions: filename -> atlas mm along the slicing axis"
    )
    angles: Annotated[StackAngles | None, BeforeValidator(_no_angles)] = _given(
        "Host-given cutting angles: {pitch, yaw} degrees for the whole stack "
        "or {filename: {pitch, yaw}} per section"
    )
    orientation: dict[str, Orientation] | None = _given(
        'Host-supplied orientation: filename -> {"flip": true|false, "rotation_deg": 0|90|180|270}'
    )
    transforms: dict[str, Affine] | None = _given(
        "Host-supplied in-plane transforms: filename -> six numbers [a, b, tx, c, d, ty] "
        "(the normalized affine on the oriented section) or a saved transform record"
    )
    damaged: dict[str, str] | None = _given(
        "Notes on damaged tissue: filename -> note; notes alone do not exclude atlas "
        "regions from fits"
    )
    damaged_regions: dict[str, list[RegionEntry]] | None = _given(
        'Damage marks: filename -> atlas region entries ("CTX", "root:right": a hemisphere '
        "of the animal), as mark_damage takes them"
    )
    pixel_size_um: Micrometres | dict[str, Micrometres] | None = _given(
        "Micrometres per pixel of the section images: one number for every file, or "
        "filename -> micrometres per pixel. Default (and for a file the mapping does not "
        "name): read from each file's TIFF/OME tags"
    )
    channel_names: list[str] | None = _given(
        "The names of the image files' channels, in order (a host's)"
    )
    cells: list[CellsEntry] | None = _given(
        'Cell maps: a list of channels, each {"channel": name, "marker": what it marks, and '
        'its cells by "files" ({filename: table or label mask}), "folder" or "table"}'
    )

    @field_validator("cells", mode="after")
    @classmethod
    def _cells_read(cls, value: list[CellsEntry] | None) -> list[CellsEntry] | None:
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
        return cast("dict[str, JsonValue]", self.model_dump(mode="json"))


INPUT_KEYS: tuple[str, ...] = tuple(Inputs.model_fields)


class JobSpec(Strict):
    """The settings of one registration job, the same on every door."""

    image_folder: Annotated[
        str, Field(description="The folder of section images (the commands' positional argument)")
    ]
    images: Annotated[
        dict[str, str],
        Field(
            description="Each section's image file by section name, in section order (a "
            "project's brain lists its files where they are); empty: every image in "
            "image_folder, named by its file name"
        ),
    ] = Field(default_factory=dict)
    tasks: Annotated[
        list[Task],
        Field(
            description="A subset of position, transform and nonlinear: "
            "position places and orders the sections, transform aligns them "
            "in-plane, nonlinear deforms each linearly aligned section. A task left "
            "out takes its answer from the inputs that supply it (inputs.positions, "
            "inputs.transforms ...). Default: all three, except a task the supplied "
            "answers already settle: position when inputs.positions names every "
            "section, transform when inputs.transforms does, and with a registration "
            "file only nonlinear (the imported linear registration kept as it is)"
        ),
    ] = Field(default_factory=lambda: list(ALL_TASKS))
    atlas: Annotated[str, Field(description="BrainGlobe atlas name")] = DEFAULT_ATLAS
    plane: Annotated[
        Plane,
        Field(
            description="Slicing plane (normal axis). Position is interpreted along this axis "
            "(AP for coronal, ML for sagittal, DV for horizontal)."
        ),
    ] = "coronal"
    image_resolution: Annotated[
        ImageResolution,
        Field(description="Size of the pictures the agent is shown; auto lets it choose per call"),
    ] = "auto"
    facts: Annotated[
        list[str],
        Field(description="A fact about this stack, passed to the agent verbatim (repeatable)"),
    ] = Field(default_factory=list)
    inputs: Annotated[
        Inputs, Field(description="What the host already knows per section (Inputs)")
    ] = Field(default_factory=lambda: Inputs())
    job_dir: Annotated[
        str | None,
        Field(
            description="Put the job folder (state files, section histories, pictures, "
            "results) here instead of <image_folder>/langslice. A folder holding "
            "the job of another image folder is refused",
            exclude_if=_is_none,
        ),
    ] = None
    position: PositionSpec = Field(default_factory=lambda: PositionSpec())
    resume: Annotated[
        bool,
        Field(description="Ignore any existing state and start over"),
    ] = True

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
        """Return the settings of this job the core reads (:class:`ImageSettings`)."""
        stack_um, file_um = self.inputs.pixel_sizes()
        names = self.inputs.channel_names
        return ImageSettings(
            atlas=self.atlas,
            plane=as_plane(self.plane),
            stack_pixel_size_um=stack_um,
            file_pixel_sizes_um=file_um,
            channel_names=None if names is None else tuple(names),
            picture_level=self.image_resolution,
            missing_transform=self.missing_transform(),
            cell_channels=cell_channels(self.inputs.cells),
        )

    def missing_transform(self) -> str:
        """Return what a fit says of a section with no written transform (:data:`NO_TRANSFORM`)."""
        if self.has("transform"):
            return NO_TRANSFORM
        return NO_TRANSFORM_LINEAR_OFF

    @property
    def thickness_mm(self) -> float | None:
        value = self.position.thickness_um
        return value / 1000.0 if value is not None else None

    @property
    def interval_mm(self) -> float | None:
        value = self.position.interval_um
        return value / 1000.0 if value is not None else None

    @property
    def start_mm(self) -> float | None:
        """The first section's initial position (``position.start_mm``)."""
        value = self.position.start_mm
        return float(value) if value is not None else None

    def to_dict(self) -> dict[str, Any]:
        """The spec as ``job.json`` holds it: JSON values, settings never given left out."""
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JobSpec:
        """Rebuild from :meth:`to_dict` output; ``ValueError`` naming each problem in a sentence.

        Settings that no longer exist (:data:`RETIRED_SETTINGS`, :data:`RETIRED_TASK_SETTINGS`),
        which older job folders still hold, are read past."""
        kept = {key: value for key, value in data.items() if key not in RETIRED_SETTINGS}
        for task, retired in RETIRED_TASK_SETTINGS.items():
            held = kept.get(task)
            if isinstance(held, dict):
                task_settings = cast("dict[str, Any]", held)
                kept[task] = {
                    key: value for key, value in task_settings.items() if key not in retired
                }
        try:
            return cls.model_validate(kept)
        except ValidationError as exc:
            raise ValueError(said_problems(exc, "job setting")) from None

    def with_changes(self, **updates: Any) -> JobSpec:
        """A spec like this one with *updates* (``inputs=...``), checked as a new spec is."""
        changed = {
            key: value.to_json() if isinstance(value, Inputs) else value
            for key, value in updates.items()
        }
        return self.from_dict({**self.to_dict(), **changed})

    @classmethod
    def make(
        cls,
        image_folder: str | os.PathLike[str],
        *,
        tasks: Sequence[str] | None = None,
        inputs: Mapping[str, Any] | Inputs | None = None,
        registration: bool = False,
        job_dir: str | os.PathLike[str] | None = None,
        progress: Callable[[Any], None] | None = None,
        **settings: Any,
    ) -> JobSpec:
        """The spec of a new job, the one way every door makes it.

        *image_folder* and *job_dir* are made absolute. *inputs* are checked once
        (:func:`read_inputs`). *registration* says a linear registration made elsewhere will
        be imported: it supplies every section's placement, so inputs that do too are refused.
        *tasks* None takes :func:`default_tasks`. *settings* are any other fields, checked as
        :meth:`from_dict` checks them (``ValueError``). A folder holding slides, with no
        ``images`` given, lists its section images with each slide's sections converted into
        the job folder (:func:`langslice.job.converting.folder_images`, *progress* hearing it).
        """
        folder = _absolute(image_folder)
        if not settings.get("images") and os.path.isdir(folder):
            from langslice.job.converting import folder_images

            listed = folder_images(folder, job_dir, progress=progress)
            if listed:
                settings = {**settings, "images": listed}
        supplied = read_inputs(inputs)
        if registration:
            clashes = [key for key in REGISTRATION_SUPPLIES if getattr(supplied, key)]
            if clashes:
                raise ValueError(
                    "A registration file supplies every section's position, cutting angles, "
                    f"orientation and transform; it cannot be combined with {clashes}"
                )
        return cls.from_dict(
            {
                **settings,
                "image_folder": folder,
                "tasks": list(tasks)
                if tasks is not None
                else default_tasks(
                    folder, supplied, registration=registration, names=settings.get("images")
                ),
                "inputs": supplied.to_json(),
                **({} if job_dir is None else {"job_dir": _absolute(job_dir)}),
            }
        )


REGISTRATION_SUPPLIES = ("positions", "transforms", "angles", "orientation")
"""The inputs a registration file supplies for every section."""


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
        if problem["type"] == "extra_forbidden":
            continue
        place = within + ".".join(str(part) for part in problem["loc"])
        text = problem["msg"].removeprefix("Value error, ")
        said.append(f"{place}: {text}" if place else text)
    return "; ".join(said)


def read_inputs(inputs: Mapping[str, Any] | Inputs | None) -> Inputs:
    """*inputs* checked as :class:`Inputs`; ``ValueError`` names each wrong entry."""
    if isinstance(inputs, Inputs):
        return inputs
    try:
        return Inputs.model_validate(dict(inputs or {}))
    except ValidationError as exc:
        raise ValueError(said_problems(exc, "inputs key", "inputs.")) from None


def _absolute(path: str | os.PathLike[str]) -> str:
    return os.path.abspath(os.path.expanduser(os.fspath(path)))


def default_tasks(
    image_folder: str | os.PathLike[str],
    inputs: Inputs,
    *,
    registration: bool = False,
    names: Mapping[str, str] | None = None,
) -> list[str]:
    """The tasks of a job whose ``tasks`` are not given, the same on every door.

    Every task is on unless the supplied answers settle it: ``position`` is off when
    ``inputs.positions`` names every section of *image_folder*, ``transform`` when
    ``inputs.transforms`` does, and both when a linear *registration* made elsewhere is given,
    leaving ``nonlinear``, which nothing a host supplies settles. *names* are the job's
    listed section images, when it lists them.
    """
    if registration:
        return ["nonlinear"]
    sections: set[str] = set(names or {})
    if not sections and os.path.isdir(image_folder):
        from langslice.core.sections.discovery import discover_slices

        sections = {os.path.basename(path) for path in discover_slices(os.fspath(image_folder))}

    def supplied(key: str) -> bool:
        return bool(sections) and sections <= inputs.named(key)

    settled = {"position": supplied("positions"), "transform": supplied("transforms")}
    return [task for task in ALL_TASKS if not settled.get(task, False)]
