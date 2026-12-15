"""The job spec: one filled form per ``langslice linear`` run.

A host (the commands, MCP, the library) fills a :class:`JobSpec` and hands
it to :func:`langslice.agent.engine.run`. Every checkbox a user sees maps
to a field here; nothing else is user-facing. ``tasks`` are the steps asked
of the agent; a step left out takes its answer from ``inputs``, and the job
statement says so with the reason. Every tool is there in every run: what the
person wants left alone reaches the agent as an instruction, never as a tool
taken away or a write refused.

Every setting is defined once, here, as a field of a frozen Pydantic model:
its type, its default, its validation, a one-line description (the help of its
flag) and, in ``Annotated`` metadata, what the commands add
(:class:`~langslice.job.settings.walk.Cli`). The doors derive from it
(:func:`~langslice.job.settings.walk.leaves`): the same default on every door.
A spec is never changed in place; ``model_copy(update=...)`` makes the one
that differs.

See ``docs/reference/settings.md`` for the design this mirrors.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, cast, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from langslice.core.atlas.regions import UNSIDED_PLANE, split_side
from langslice.core.sections.cells import cell_channels
from langslice.core.space import Plane, as_plane
from langslice.core.workspace import ImageSettings
from langslice.job.settings.walk import Cli, Holds

Task = Literal["position", "transform", "nonlinear"]
Preprocess = Literal["auto", "none"]
ImageResolution = Literal["low", "medium", "high", "auto"]
Reasoning = Literal["low", "medium", "high", "xhigh", "max"]

ALL_TASKS: tuple[Task, ...] = get_args(Task)

DEFAULT_ATLAS = "allen_mouse_25um"

ANGLE_KEYS: tuple[str, ...] = ("pitch", "yaw")

NO_TRANSFORM = "A written affine transform is required: give the section a transform first"


NO_TRANSFORM_LINEAR_OFF = (
    "A written affine transform is required, and Linear is off for this job, "
    "so nothing here writes one. Supply the in-plane transforms with the job "
    "(inputs.transforms; --transforms on `langslice job FOLDER init`), or "
    "switch Linear on (task transform) and write the section's transform first."
)
"""What a fit says of a section with no written transform when Linear is off."""


def _degrees(value: Any, where: str) -> float:
    if isinstance(value, (bool, dict, list, tuple)) or value is None:
        raise ValueError(f"{where} must be a number of degrees; got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a number of degrees; got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{where} must be finite; got {value!r}")
    return number


def _angle_pair(value: dict[str, Any], where: str) -> tuple[float, float]:
    strange = sorted(str(key) for key in value if key not in ANGLE_KEYS)
    if strange:
        raise ValueError(f"{where} takes only pitch and yaw; got {strange}")
    pitch, yaw = (_degrees(value.get(key, 0.0), f"{where}.{key}") for key in ANGLE_KEYS)
    return pitch, yaw


def supplied_angles(
    value: Any,
) -> tuple[tuple[float, float] | None, dict[str, tuple[float, float]]]:
    """``inputs.angles`` read: ``(stack, per_section)``.

    Two forms. Stack-wide, ``{"pitch": deg, "yaw": deg}`` (the CLI's
    ``--pitch``/``--yaw``): every section gets that plane, returned as
    ``((pitch, yaw), {})``. Per section, ``{filename: {"pitch": deg,
    "yaw": deg}, ...}`` (a registration made elsewhere, each section's own
    plane): returned as ``(None, {filename: (pitch, yaw)})``; a section it
    does not name keeps the flat plane. A missing part is 0. The form is
    read from the values (numbers or objects); a mapping that mixes the two
    is refused, as are other keys in an angle, and non-finite or
    non-numeric degrees (``ValueError``). Empty or None: ``(None, {})``.
    """
    if value is None or value == {}:
        return None, {}
    if not isinstance(value, dict):
        raise ValueError(
            "inputs.angles must be {pitch, yaw} for the whole stack, or "
            "{filename: {pitch, yaw}} per section"
        )
    nested = [key for key, item in value.items() if isinstance(item, dict)]
    if not nested:
        return _angle_pair(value, "inputs.angles"), {}
    if len(nested) != len(value):
        flat = sorted(str(key) for key in value if key not in nested)
        raise ValueError(
            f"inputs.angles mixes the stack-wide form ({flat}) with per-section "
            "entries; give either {pitch, yaw} for the whole stack or "
            "{filename: {pitch, yaw}} for each section"
        )
    return None, {
        str(name): _angle_pair(item, f"inputs.angles[{name!r}]") for name, item in value.items()
    }


def _micrometres(value: Any, where: str) -> float:
    try:
        um = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be micrometres per pixel; got {value!r}") from None
    if not math.isfinite(um) or um <= 0:
        raise ValueError(f"{where} must be a positive, finite µm per pixel; got {value!r}")
    return um


def supplied_pixel_sizes(value: Any) -> tuple[float | None, dict[str, float]]:
    """``inputs.pixel_size_um`` read: ``(stack, per_section)``.

    Two forms. One number (the CLI's ``--pixel-size-um``): every file has that
    µm per pixel, returned as ``(um, {})``. Per file, ``{filename: um, ...}``
    (files of one stack scanned or exported at different sizes): returned as
    ``(None, {filename: um})``; a file it does not name falls back to its own
    tags. Non-numeric, non-finite or non-positive sizes are refused
    (``ValueError``). None or empty: ``(None, {})``.
    """
    if value is None or value == {}:
        return None, {}
    if isinstance(value, dict):
        return None, {
            str(name): _micrometres(um, f"inputs.pixel_size_um[{name!r}]")
            for name, um in value.items()
        }
    return _micrometres(value, "inputs.pixel_size_um"), {}


def supplied_damaged_regions(value: object, plane: str) -> dict[str, list[str]]:
    """Read ``inputs.damaged_regions``: ``{filename: [region entry, ...]}``.

    The host's damage marks per section: atlas region acronyms or ids, each
    optionally one hemisphere of the animal (``"root:right"``), as
    ``mark_damage`` takes them. The atlas checks the names when the job
    opens; here the shape and the sides.

    Parameters
    ----------
    value
        ``inputs.damaged_regions`` as given (None or empty: none).
    plane
        The job's plane: a side on a sagittal job is refused.

    Returns
    -------
    dict
        Filename -> its entries, as given.

    Raises
    ------
    ValueError
        For another shape, an unknown side, or a side on a sagittal job.
    """
    if value is None or value == {}:
        return {}
    shape = "inputs.damaged_regions must be {filename: [region, ...]}"
    if not isinstance(value, dict):
        raise ValueError(shape)
    marks: dict[str, list[str]] = {}
    entries = cast("dict[object, object]", value)
    for name, regions in entries.items():
        if not isinstance(regions, (list, tuple)):
            raise ValueError(shape)
        listed = [str(entry) for entry in cast("list[object]", regions)]
        sides = [split_side(entry)[1] for entry in listed]
        one_sided = any(side is not None for side in sides)
        if plane == UNSIDED_PLANE and one_sided:
            raise ValueError(
                f"inputs.damaged_regions[{name!r}]: a sagittal section lies "
                "within one hemisphere, so a region cannot be limited to one "
                "side"
            )
        marks[str(name)] = listed
    return marks


class Strict(BaseModel):
    """What every model of the settings shares: no unknown key, no change
    after it is made, and a value of the type it is declared as."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PositionSpec(Strict):
    """Knobs of the ``position`` task; the cutting protocol rides along."""

    thickness_um: Annotated[
        int | None,
        Field(gt=0, description="Known section thickness in microns; omit if unknown"),
        Cli(metavar="UM"),
    ] = None
    interval_um: Annotated[
        int | None,
        Field(
            gt=0,
            description="Known section interval in microns: the spacing of the "
            "sections' initial positions; omit to spread them over the atlas",
        ),
        Cli(metavar="UM"),
    ] = None
    start_mm: Annotated[
        int | float | None,
        Field(
            description="The first section's initial atlas position in mm; omit to "
            "centre the stack in the atlas"
        ),
        Cli(metavar="MM"),
    ] = None
    strict_interval: Annotated[
        bool,
        Field(description="Sections must sit exactly one interval apart"),
        Cli(),
    ] = False
    playbook: Annotated[
        bool,
        Field(
            description="Add optional positioning guidance: compare candidate planes "
            "and regions, write supported placements, revisit uncertainty and "
            "review the stack"
        ),
        Cli(),
    ] = False
    notes: Annotated[
        str,
        Field(
            description="The user's notes for the position task, shown to the agent "
            "with the task (one line each; PositionSpec.notes)"
        ),
        Cli(metavar="TEXT"),
    ] = ""

    @field_validator("start_mm")
    @classmethod
    def _finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("start_mm must be a number of atlas millimetres or null")
        return value

    @model_validator(mode="after")
    def _interval_for_strict(self) -> PositionSpec:
        if self.strict_interval and self.interval_um is None:
            raise ValueError("strict_interval requires a supplied interval_um")
        return self


class TransformSpec(Strict):
    """Knobs of the ``transform`` task."""

    hemisphere_cue: Annotated[
        str,
        Field(description="What marks a hemisphere in these sections (a notch, an injection...)"),
        Cli(metavar="TEXT"),
    ] = ""
    angles: Annotated[
        bool,
        Field(description="Let the agent set the cutting angles"),
        Cli(),
    ] = False
    notes: Annotated[
        str,
        Field(
            description="The user's notes for the transform task, shown to the agent "
            "with the task (one line each; TransformSpec.notes)"
        ),
        Cli(metavar="TEXT"),
    ] = ""


class NonlinearSpec(Strict):
    """Knobs of the ``nonlinear`` task: a deformation per section on top of
    its linear placement, fitted to the stain."""

    notes: Annotated[
        str,
        Field(
            description="The user's notes for the nonlinear task, shown to the agent "
            "with the task (one line each; NonlinearSpec.notes)"
        ),
        Cli(metavar="TEXT"),
    ] = ""
    require_deformation: Annotated[
        bool,
        Field(
            description="Nonlinear task: submit is refused until every section carries "
            "a deformation (NonlinearSpec.require_deformation); otherwise a "
            "deformation is the agent's choice"
        ),
        Cli(),
    ] = False

    @model_serializer(mode="wrap")
    def _compact(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = cast("dict[str, Any]", handler(self))
        if not data.get("require_deformation"):
            data.pop("require_deformation", None)
        return data


class Inputs(Strict):
    """What a host already knows per section, the keys of ``JobSpec.inputs``.

    The spec keeps the mapping as given; this model says which keys exist,
    what each is and how the commands take it.
    """

    order: Annotated[
        Any,
        Field(description="Host-supplied order: a JSON file path or inline JSON list of filenames"),
        Cli(kind="json", metavar="JSON"),
    ] = None
    positions: Annotated[
        Any,
        Field(
            description="Host-supplied positions: a JSON file path or inline JSON mapping "
            "filename -> mm"
        ),
        Cli(kind="json", metavar="JSON"),
    ] = None
    angles: Annotated[
        Any,
        Field(
            description="Host-given cutting angles: {pitch, yaw} degrees for the whole stack "
            "(--pitch, --yaw), or {filename: {pitch, yaw}} per section (--section-angles)"
        ),
    ] = None
    orientation: Annotated[
        Any,
        Field(
            description="Host-supplied orientation: JSON file or inline mapping of "
            'filenames to {"flip": true|false, "rotation_deg": 0|90|180|270}'
        ),
        Cli(kind="json", metavar="JSON"),
    ] = None
    transforms: Annotated[
        Any,
        Field(
            description="Host-supplied calibrated linear transforms: JSON file or "
            "inline mapping of filenames to saved transform records"
        ),
        Cli(kind="json", metavar="JSON"),
    ] = None
    damaged: Annotated[
        Any,
        Field(
            description="Notes on damaged tissue: JSON file or inline mapping of "
            "filenames to notes; notes alone do not exclude atlas regions from "
            "fits"
        ),
        Cli(kind="json", metavar="JSON"),
    ] = None
    damaged_regions: Annotated[
        Any,
        Field(
            description="Damage marks: JSON file or inline mapping of filenames to "
            'atlas region entries ("CTX", "root:right": a hemisphere of the '
            "animal), which every fit leaves out, as mark_damage takes them"
        ),
        Cli(kind="json", metavar="JSON"),
    ] = None
    pixel_size_um: Annotated[
        Any,
        Field(
            description="Micrometres per pixel of the section images: one number for "
            "every file, or a JSON file or inline mapping of filenames to "
            "micrometres per pixel. Default (and for a file the mapping does not "
            "name): read from each file's TIFF/OME tags"
        ),
        Cli(kind="json", metavar="UM|JSON"),
    ] = None
    channel_names: Annotated[
        Any,
        Field(description="The names of the image files' channels, in order (a host's)"),
    ] = None
    cells: Annotated[
        Any,
        Field(
            description="Cell maps: JSON file or inline list of channels, each "
            '{"channel": name, "marker": what it marks, and its cells by "files" '
            '({filename: table or label mask}), "folder" (matched to the sections by '
            'name) or "table" (one table, rows named by "section_column"); optional '
            '"columns", "units" (px|um), "pixel_size_um", "transform"}. make_image '
            "draws a channel's cells as an image (its cells recipe); export_maps places "
            "every cell in the atlas (cells_ccf.csv)"
        ),
        Cli(kind="json", metavar="JSON"),
    ] = None


INPUT_KEYS: tuple[str, ...] = tuple(Inputs.model_fields)


class JobSpec(Strict):
    """One whole ``langslice linear`` run, host-agnostic."""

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
            description="Comma-separated subset of position,transform,nonlinear: "
            "position places and orders the sections, transform aligns them "
            "in-plane, nonlinear deforms each linearly aligned section. A task left "
            "out takes its answer from the flags that supply it (--positions, "
            "--transforms ...). Default: all three, except a task the supplied "
            "answers already settle: position when --positions names every "
            "section, transform when --transforms does, and with --registration "
            "only nonlinear (the imported linear registration kept as it is)"
        ),
        Cli(kind="csv", deferred=True),
    ] = Field(default_factory=lambda: list(ALL_TASKS))
    atlas: Annotated[str, Field(description="BrainGlobe atlas name"), Cli()] = DEFAULT_ATLAS
    plane: Annotated[
        Plane,
        Field(
            description="Slicing plane (normal axis). Position is interpreted along this axis "
            "(AP for coronal, ML for sagittal, DV for horizontal)."
        ),
        Cli(),
    ] = "coronal"
    preprocess: Annotated[
        Preprocess,
        Field(
            description="How each section's preprocessed image is made: auto blends the "
            "channels with local contrast enhancement, none takes the file as "
            "read, in gray. It is the image the agent sees first "
            "and the one every fit reads unless the agent "
            "names another section image. The image files are never modified"
        ),
        Cli(),
    ] = "auto"
    image_resolution: Annotated[
        ImageResolution,
        Field(description="Size of the pictures the agent is shown; auto lets it choose per call"),
        Cli(),
    ] = "auto"
    facts: Annotated[
        list[str],
        Field(description="A fact about this stack, passed to the agent verbatim (repeatable)"),
        Cli(kind="repeat", metavar="TEXT"),
    ] = Field(default_factory=list)
    inputs: Annotated[
        dict[str, Any],
        Field(description="What the host already knows per section (the keys of Inputs)"),
        Holds(Inputs),
    ] = Field(default_factory=dict)
    out: Annotated[
        str | None,
        Field(description="Results JSON path. Default: <job folder>/exports/linear_results.json"),
        Cli(),
    ] = None
    job_dir: Annotated[
        str | None,
        Field(
            description="Put the job folder (checkpoint, section histories, pictures, "
            "results) here instead of <image_folder>/langslice. A folder holding "
            "the job of another image folder is refused"
        ),
        Cli(metavar="PATH"),
    ] = None
    host_preprocessing: Annotated[
        dict[str, Any] | None,
        Field(description="A host's own preprocessing settings (the library's)"),
    ] = None
    position: PositionSpec = Field(default_factory=PositionSpec)
    transform: TransformSpec = Field(default_factory=TransformSpec)
    nonlinear: NonlinearSpec = Field(default_factory=NonlinearSpec)
    model: Annotated[
        str | None,
        Field(description="Model name for the agent session"),
        Cli(group="session"),
    ] = None
    reasoning: Annotated[
        Reasoning | None,
        Field(
            description="Reasoning effort for models that expose one. Default: the provider's own"
        ),
        Cli(group="session"),
    ] = None
    debrief: Annotated[
        bool,
        Field(description="Skip the post-submit debrief question (what tools the agent missed)"),
        Cli(group="session"),
    ] = True
    force_view: Annotated[
        bool,
        Field(
            description="The change and fitting tools always return their picture: "
            "their view argument is not offered (JobSpec.force_view)"
        ),
        Cli(),
    ] = False
    resume: Annotated[
        bool,
        Field(description="Ignore any existing checkpoint and start over"),
        Cli(group="resume"),
    ] = True

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs_checked(cls, value: Any) -> dict[str, Any]:
        try:
            held = dict(value or {})
        except (TypeError, ValueError):
            raise ValueError(f"inputs must be a mapping of {list(INPUT_KEYS)}") from None
        strange = sorted(str(key) for key in held if key not in INPUT_KEYS)
        if strange:
            raise ValueError(
                f"Unknown inputs key(s) {strange}; inputs takes only {list(INPUT_KEYS)}"
            )
        supplied_angles(held.get("angles"))
        supplied_pixel_sizes(held.get("pixel_size_um"))
        cell_channels(held.get("cells"))
        return held

    @model_validator(mode="after")
    def _settled(self) -> JobSpec:
        supplied_damaged_regions(self.inputs.get("damaged_regions"), self.plane)
        return self

    @model_serializer(mode="wrap")
    def _compact(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = cast("dict[str, Any]", handler(self))
        if data.get("job_dir") is None:
            data.pop("job_dir", None)
        if not data.get("force_view"):
            data.pop("force_view", None)
        return data

    def has(self, task: str) -> bool:
        """Whether *task* is asked of this run (in ``tasks``). A task left out is
        said in the job statement, with what the host supplied for it; nothing
        takes a tool away or refuses a write for it."""
        return task in self.tasks

    @property
    def active_tasks(self) -> list[str]:
        """The tasks asked (:meth:`has`), in :data:`ALL_TASKS` order."""
        return [task for task in ALL_TASKS if self.has(task)]

    def image_settings(self) -> ImageSettings:
        """Return the settings of this job the core reads.

        Returns
        -------
        ImageSettings
            The atlas and plane, how the sections are shown, the pixel
            sizes and channel names the host gave, the picture level, the
            whole form as text and
            what a fit says of a section with no written transform.
        """
        inputs: dict[str, object] = self.inputs
        supplied = inputs.get("pixel_size_um")
        stack_um, file_um = supplied_pixel_sizes(supplied)
        names = inputs.get("channel_names")
        channel_names = None
        if isinstance(names, list):
            listed = cast("list[object]", names)
            channel_names = tuple(str(name) for name in listed)
        form = self.to_dict()
        return ImageSettings(
            atlas=self.atlas,
            plane=as_plane(self.plane),
            preprocess=self.preprocess,
            host_preprocessing=self.host_preprocessing,
            supplied_pixel_size=supplied,
            stack_pixel_size_um=stack_um,
            file_pixel_sizes_um=file_um,
            channel_names=channel_names,
            picture_level=self.image_resolution,
            settings_text=json.dumps(form, sort_keys=True, default=str),
            missing_transform=self.missing_transform(),
            cell_channels=cell_channels(inputs.get("cells")),
        )

    def missing_transform(self) -> str:
        """Return what a fit says of a section with no written transform.

        Returns
        -------
        str
            :data:`NO_TRANSFORM`; for a job whose Linear task is off,
            :data:`NO_TRANSFORM_LINEAR_OFF`.
        """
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
        """The spec as ``job.json`` holds it: JSON values, a setting at its
        empty value left out where the file never listed it."""
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobSpec:
        """Rebuild from :meth:`to_dict` output.

        ``ValueError`` naming each problem in a sentence: an unknown key as
        ``Unknown job setting(s) [...]`` (a nested one as ``section.key``), a
        refused value by its own message, a wrong type by its place.
        """
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            problems = exc.errors()
            unknown = sorted(
                ".".join(str(part) for part in problem["loc"])
                for problem in problems
                if problem["type"] == "extra_forbidden"
            )
            said = [f"Unknown job setting(s) {unknown}"] if unknown else []
            for problem in problems:
                if problem["type"] == "extra_forbidden":
                    continue
                place = ".".join(str(part) for part in problem["loc"])
                text = problem["msg"].removeprefix("Value error, ")
                said.append(
                    f"{place}: {text}" if place and problem["type"] != "value_error" else text
                )
            raise ValueError("; ".join(said)) from None

    def with_changes(self, **updates: Any) -> JobSpec:
        """A spec like this one with *updates* (``inputs=...``),
        checked as a new spec is."""
        return self.from_dict({**self.to_dict(), **updates})

    @classmethod
    def make(
        cls,
        image_folder: str | os.PathLike[str],
        *,
        tasks: Sequence[str] | None = None,
        inputs: Mapping[str, Any] | None = None,
        registration: bool = False,
        job_dir: str | os.PathLike[str] | None = None,
        **settings: Any,
    ) -> JobSpec:
        """The spec of a new job, the one way every door makes it (the
        commands' job flags, ``create_job``, ``langslice job FOLDER init``).

        *image_folder* and *job_dir* are made absolute. *inputs* are read
        once (:func:`supplied_inputs`). *registration* says a linear
        registration file made elsewhere will be imported
        (``langslice.toolbox.jobs.with_registration``): it supplies every
        section's placement, so inputs that do too are refused. *tasks* None
        takes :func:`default_tasks`. *settings* are any other fields, checked
        as :meth:`from_dict` checks them (``ValueError``).
        """
        folder = _absolute(image_folder)
        supplied = supplied_inputs(inputs or {})
        if registration:
            clashes = [key for key in REGISTRATION_SUPPLIES if supplied.get(key)]
            if clashes:
                raise ValueError(
                    "A registration file supplies every section's position, cutting angles, "
                    f"orientation and transform; it cannot be combined with {clashes}"
                )
        made = cls.from_dict(
            {
                **settings,
                "image_folder": folder,
                "tasks": list(tasks)
                if tasks is not None
                else default_tasks(folder, supplied, registration=registration),
                "inputs": supplied,
                **({} if job_dir is None else {"job_dir": _absolute(job_dir)}),
            }
        )
        if registration and made.transform.angles:
            raise ValueError(
                "A registration file supplies every section's cutting angles; it cannot be "
                "combined with transform.angles (--transform-angles)"
            )
        return made


REGISTRATION_SUPPLIES = ("positions", "transforms", "angles", "orientation")
"""The inputs a registration file supplies for every section."""


def _absolute(path: str | os.PathLike[str]) -> str:
    return os.path.abspath(os.path.expanduser(os.fspath(path)))


def supplied_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """*inputs* (``JobSpec.inputs``) as a job keeps them: positions as
    millimetres, a transform given as six numbers ``[a, b, tx, c, d, ty]``
    (LangSlice's normalized in-plane affine on the oriented section,
    ``langslice.core.geometry.affine``) as a transform dictionary (one given
    as a dictionary kept as it is), the cutting angles in either form as plain
    degrees (:func:`supplied_angles`), each orientation as a dictionary; the
    other keys as given. ``ValueError`` saying which entry is wrong."""
    held = dict(inputs)
    if held.get("positions"):
        held["positions"] = {
            str(name): _millimetres(name, mm) for name, mm in dict(held["positions"]).items()
        }
    if held.get("transforms"):
        held["transforms"] = {
            str(name): _transform(str(name), value)
            for name, value in dict(held["transforms"]).items()
        }
    if held.get("angles"):
        stack, sections = supplied_angles(dict(held["angles"]))
        held["angles"] = (
            {"pitch": stack[0], "yaw": stack[1]}
            if stack is not None
            else {name: {"pitch": pitch, "yaw": yaw} for name, (pitch, yaw) in sections.items()}
        )
    if held.get("orientation"):
        held["orientation"] = {
            str(name): dict(value) for name, value in dict(held["orientation"]).items()
        }
    if isinstance(held.get("pixel_size_um"), Mapping):
        held["pixel_size_um"] = dict(held["pixel_size_um"])
    return held


def _millimetres(name: object, value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"positions[{name!r}] must be atlas millimetres, a number") from exc


def _transform(name: str, value: Any) -> dict[str, Any]:
    """One supplied transform as a transform dictionary (see :func:`supplied_inputs`)."""
    if isinstance(value, Mapping):
        return dict(value)
    try:
        params = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"transforms[{name!r}] must be six numbers [a, b, tx, c, d, ty] "
            "or a transform dictionary"
        ) from exc
    if len(params) != 6 or not all(math.isfinite(item) for item in params):
        raise ValueError(f"transforms[{name!r}] must be six finite numbers [a, b, tx, c, d, ty]")
    return {
        "kind": "interactive",
        "params": params,
        "mirrored": params[0] * params[4] - params[1] * params[3] < 0,
    }


def default_tasks(
    image_folder: str | os.PathLike[str],
    inputs: Mapping[str, object],
    *,
    registration: bool = False,
) -> list[str]:
    """The tasks of a job whose ``tasks`` are not given, the same on every door.

    Every task is on unless the job's supplied answers already settle it:
    ``position`` is off when ``inputs.positions`` names every section of
    *image_folder*, ``transform`` when ``inputs.transforms`` does, and both
    when a linear registration made elsewhere is given (*registration*: it
    supplies every section's position and transform), leaving ``nonlinear``,
    which nothing a host supplies settles.
    """
    if registration:
        return ["nonlinear"]
    names: set[str] = set()
    if os.path.isdir(image_folder):
        from langslice.core.sections.discovery import discover_slices

        names = {os.path.basename(path) for path in discover_slices(os.fspath(image_folder))}

    def supplied(key: str) -> bool:
        held = inputs.get(key)
        return bool(names) and isinstance(held, Mapping) and names <= set(held)

    settled = {"position": supplied("positions"), "transform": supplied("transforms")}
    return [task for task in ALL_TASKS if not settled.get(task, False)]
