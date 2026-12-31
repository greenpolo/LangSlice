"""One section's state: order, orientation, position, angles, registration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, cast

from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    WrapSerializer,
    model_validator,
)

from langslice.core.jsonable import JsonValue
from langslice.core.stack.affine import StoredAffine
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.images import ImageRef
from langslice.core.stack.landmarks import Landmarks
from langslice.core.stack.part import Flag, Number, Shape, Whole

ROTATIONS = (0, 90, 180, 270)

Angles = tuple[float, float]

FLAT: Angles = (0.0, 0.0)


def _angles_in(value: object) -> object:
    if value is None:
        return FLAT
    if isinstance(value, Mapping):
        return (value.get("pitch", 0.0), value.get("yaw", 0.0))
    return value


def _angles_out(angles: Angles) -> dict[str, float]:
    return {"pitch": angles[0], "yaw": angles[1]}


def _landmarks_in(value: object) -> object:
    return value or None


def _landmarks_out(value: Landmarks | None, handler: SerializerFunctionWrapHandler) -> Any:
    return {} if value is None else handler(value)


CuttingAngles = Annotated[
    tuple[Number, Number], BeforeValidator(_angles_in), PlainSerializer(_angles_out)
]
SectionLandmarks = Annotated[
    Landmarks | None, BeforeValidator(_landmarks_in), WrapSerializer(_landmarks_out)
]


class MixedAngles(ValueError):
    """Signal a stack whose sections have different cutting angles, so none is stack-wide."""


PositionSource = Literal["initial", "input", "written"]

INITIAL: PositionSource = "initial"
INPUT: PositionSource = "input"
WRITTEN: PositionSource = "written"


class SectionRecord(Shape):
    """Hold everything the run knows or proposes about one section image.

    Mutable: the job's live state, written in the job's write block and
    replaced by a new record when another process saved it; its parts are frozen
    values.

    Parameters
    ----------
    id
        The section's filename.
    index_original
        Its place in the discovered stack; ``index_corrected`` its place as ordered.
    flip
        Mirror left-right, applied after ``rotation_deg``.
    rotation_deg
        Quarter turn applied before the flip; one of :data:`ROTATIONS`.
    damaged_regions
        The atlas regions whose tissue this section is missing, or has folded
        over other anatomy: acronyms or ids, each optionally one side
        (``"CTX:left"``).
    damage_note
        What is wrong with the tissue, in words: the host's note first, then
        the agent's. A note alone does not make the section damaged.
    position_mm
        Its atlas position in millimetres: the job's initial spacing until the
        host supplies one or a tool writes one.
    position_source
        Who set the position: ``initial`` (the job's start and spacing),
        ``input`` (the host's ``inputs.positions``) or ``written`` (a tool
        or a script).
    transform
        Its in-plane affine; None until it has one.
    deformation
        The deformation it holds, on top of the linear placement it was fitted
        at; any change to position, orientation, cutting angles or affine
        clears it.
    landmarks, images, caveats
        Its landmark pairs, its made images by name, and notes the status
        lists. A row's ``layers`` key, from a folder that held a script's
        layers, is dropped as it is read.
    angles
        Its own cutting angles ``(pitch_deg, yaw_deg)``: the atlas plane every
        picture, fit and map of it is drawn at. Equal on every section of a
        stack LangSlice angled itself; a registration supplied per section
        keeps each its own.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str
    index_original: Whole
    index_corrected: Whole
    flip: Flag = False
    rotation_deg: Whole = 0
    damaged_regions: list[str] = Field(default_factory=list[str])
    damage_note: str = ""
    position_mm: Number = 0.0
    position_source: PositionSource = INITIAL
    transform: StoredAffine | None = None
    deformation: DeformationRef | None = None
    landmarks: SectionLandmarks = None
    images: dict[str, ImageRef] = Field(default_factory=dict[str, ImageRef])
    caveats: list[str] = Field(default_factory=list[str])
    angles: CuttingAngles = Field(default=FLAT, alias="cutting_angles_deg")

    @model_validator(mode="before")
    @classmethod
    def _without_layers(cls, data: object) -> object:
        """Drop the ``layers`` key of a row written while scripts could leave layers."""
        if isinstance(data, Mapping) and "layers" in data:
            return {
                key: value
                for key, value in cast("Mapping[str, object]", data).items()
                if key != "layers"
            }
        return data

    def fields_json(self, keys: Sequence[str]) -> dict[str, JsonValue]:
        """Return the section's row fields named by *keys*, as the row holds them.

        Keys are those of ``tuple(SectionRecord.model_fields)``, the cutting angles
        as ``cutting_angles_deg``.
        """
        row = self.to_json()
        return {key: row[key] for key in keys}

    def with_fields(self, fields: Mapping[str, Any]) -> SectionRecord:
        """Return a copy with the row *fields* put back and the rest kept."""
        return SectionRecord.from_json({**self.to_json(), **fields})

    def set_position(self, position_mm: float, *, source: PositionSource = WRITTEN) -> None:
        """Set the atlas position in millimetres and who set it."""
        self.position_mm = float(position_mm)
        self.position_source = source

    @property
    def damaged(self) -> bool:
        """Return whether the section has damaged regions."""
        return bool(self.damaged_regions)

    @property
    def deformation_key(self) -> str | None:
        """Return the key of the deformation the section holds, if any."""
        return None if self.deformation is None else self.deformation.key

    @property
    def pitch_deg(self) -> float:
        """Return the pitch of the section's plane, in degrees."""
        return self.angles[0]

    @property
    def yaw_deg(self) -> float:
        """Return the yaw of the section's plane, in degrees."""
        return self.angles[1]
