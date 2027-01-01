"""A section's in-plane affine, as the stack stores it."""

from __future__ import annotations

from typing import Self

from pydantic import model_validator

from langslice.core.jsonable import JsonValue
from langslice.core.stack.part import Number, Part, Point, omitted


class PhysicalAffine(Part):
    """Hold an affine as rotation, two scales, shear and shift about a pivot.

    The five affine parameters the alignment tools take, plus the shear they cannot set.
    Every affine LangSlice makes gives all of them; a host's transform may give some, and an
    affine parameter it leaves out is None. Rotation is in degrees, counter-clockwise on the
    picture; scales are 1 for none; shifts are millimetres of the section's centre from the
    plane's anatomy's; shear is 0 for none; *pivot*, the rotation centre of 0.3's in canvas
    fractions, is read and never written.
    """

    rotation_deg: Number | None = omitted()
    scale_x: Number | None = omitted()
    scale_y: Number | None = omitted()
    translate_x_mm: Number | None = omitted()
    translate_y_mm: Number | None = omitted()
    shear: Number | None = omitted()
    pivot: Point | None = omitted()


class Calibration(Part):
    """Hold the scale an affine's millimetres are measured at.

    *section_um_per_px* is micrometres per working-frame pixel (None for an imported placement
    of a section without a pixel size); *source* where the scale came from.
    """

    section_um_per_px: Number | None = None
    source: str


Row3 = tuple[Number, Number, Number]


class StoredAffine(Part):
    """Hold a section's in-plane affine, whatever made it.

    *kind* says what made it (``script``, ``interactive``, ``imported``; None for a host's that
    does not say); *fraction_to_plane_mm* the 2x3 from fractions of the oriented section to
    millimetres of the native atlas plane (QuickNII's anchoring); *params* the six numbers a host
    or 0.3 gave instead, read into an anchoring when the job opens
    (:func:`~langslice.core.stack.legacy.anchored`); *physical* the affine as parameters
    (:func:`~langslice.core.maps.section_maps.physical_of`; 0.3's at *calibration*); *note* the
    maker's note.
    """

    kind: str | None = omitted()
    fraction_to_plane_mm: tuple[Row3, Row3] | None = omitted()
    params: tuple[Number, ...] | None = omitted()
    physical: PhysicalAffine | None = omitted()
    calibration: Calibration | None = omitted()
    note: str | None = omitted()

    @model_validator(mode="after")
    def _one_form(self) -> Self:
        if (self.fraction_to_plane_mm is None) == (self.params is None):
            raise ValueError("a transform holds fraction_to_plane_mm or six params, one of them")
        return self

    @property
    def mirrored(self) -> bool:
        """Whether the 2 x 2 part has a negative determinant."""
        if self.fraction_to_plane_mm is None:
            return False
        (a, b, _tx), (c, d, _ty) = self.fraction_to_plane_mm
        return float(a) * float(d) - float(b) * float(c) < 0


def placement_fields(affine: StoredAffine | None) -> dict[str, JsonValue]:
    """What of *affine* a linear placement's key is made of: its anchoring, else its ``params``
    and ``calibration`` (null where unset)."""
    if affine is None:
        return {"params": None, "calibration": None}
    form = affine.to_json()
    if affine.fraction_to_plane_mm is not None:
        return {"fraction_to_plane_mm": form["fraction_to_plane_mm"]}
    return {"params": form["params"], "calibration": form.get("calibration")}
