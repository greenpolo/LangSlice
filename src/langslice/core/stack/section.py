"""One section's state: order, orientation, position, angles, registration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    WrapSerializer,
)

from langslice.core.stack.affine import StoredAffine
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.images import ImageRef
from langslice.core.stack.landmarks import Landmarks, Pair
from langslice.core.stack.part import Flag, Number, Shape, Whole

ROTATIONS = (0, 90, 180, 270)
Angles = tuple[float, float]
FLAT: Angles = (0.0, 0.0)
PositionSource = Literal["initial", "input", "written"]
INITIAL: PositionSource = "initial"
INPUT: PositionSource = "input"
WRITTEN: PositionSource = "written"
_ANGLES: TypeAdapter[dict[str, int | float]] = TypeAdapter(dict[str, int | float])


def _angles_in(value: object) -> object:
    if value is None:
        return FLAT
    if isinstance(value, Mapping):
        angles = _ANGLES.validate_python(value)
        return (angles.get("pitch", 0.0), angles.get("yaw", 0.0))
    return value


def _landmarks_out(value: Landmarks | None, handler: SerializerFunctionWrapHandler) -> Any:
    return {} if value is None else handler(value)


CuttingAngles = Annotated[
    tuple[Number, Number],
    BeforeValidator(_angles_in),
    PlainSerializer(lambda angles: {"pitch": angles[0], "yaw": angles[1]}),
]
SectionLandmarks = Annotated[
    Landmarks | None, BeforeValidator(lambda value: value or None), WrapSerializer(_landmarks_out)
]


class MixedAnglesError(ValueError):
    """The sections have different cutting angles, so none is stack-wide."""


class SectionRecord(Shape):
    """Everything the run knows of one section image (*id* its filename): a quarter turn
    ``rotation_deg`` before the left-right ``flip``, ``angles`` ``(pitch_deg, yaw_deg)``, and a
    deformation fitted on the linear placement, which a change of placement clears."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, ser_json_inf_nan="constants")

    id: str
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
    angles: CuttingAngles = Field(default=FLAT, alias="cutting_angles_deg")

    @property
    def damaged(self) -> bool:
        """Whether the section has damaged regions (a note alone is not damage)."""
        return bool(self.damaged_regions)

    @property
    def pairs(self) -> tuple[Pair, ...]:
        """The section's landmark pairs, in list order."""
        return () if self.landmarks is None else self.landmarks.pairs

    @property
    def deformation_key(self) -> str | None:
        """The key of the deformation the section holds, if any."""
        return None if self.deformation is None else self.deformation.key

    @property
    def pitch_deg(self) -> float:
        """The pitch of the section's plane, degrees."""
        return self.angles[0]

    @property
    def yaw_deg(self) -> float:
        """The yaw of the section's plane, degrees."""
        return self.angles[1]
