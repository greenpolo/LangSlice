"""A section's in-plane affine, as the stack stores it."""

from __future__ import annotations

from langslice.core.jsonable import JsonValue
from langslice.core.stack.part import Number, Part, Point, omitted


class PhysicalAffine(Part):
    """Hold an affine as rotation, two scales, shear and shift about a pivot.

    The five affine parameters the alignment tools take, plus the shear they cannot set.
    Every affine LangSlice makes gives all of them; a host's transform may give some, and an
    affine parameter it leaves out is None. Rotation is in degrees, counter-clockwise on the
    picture; scales are 1 for none; shifts are in millimetres of the section; shear is 0 for
    none; *pivot* is the rotation and scale centre as ``(x, y)`` canvas fractions.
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


class StoredAffine(Part):
    """Hold a section's in-plane affine, whatever made it.

    *kind* says what made it (``elastix``, ``interactive``, ``host``, ``imported``, a script's
    label; None for a host's transform that does not say); *params* are the six normalized
    numbers ``[a, b, tx, c, d, ty]``; *physical* the same affine as affine parameters (None when
    supplied as numbers only), measured at *calibration*; *note* the maker's note.
    """

    kind: str | None = omitted()
    params: tuple[Number, ...]
    physical: PhysicalAffine | None = omitted()
    calibration: Calibration | None = omitted()
    note: str | None = omitted()

    @property
    def mirrored(self) -> bool:
        """Whether the 2 x 2 part has a negative determinant."""
        if len(self.params) != 6:
            return False
        a, b, _tx, c, d, _ty = (float(v) for v in self.params)
        return a * d - b * c < 0


def placement_fields(affine: StoredAffine | None) -> dict[str, JsonValue]:
    """What of *affine* a linear placement's key is made of: its ``params`` and
    ``calibration`` (null where unset)."""
    if affine is None:
        return {"params": None, "calibration": None}
    form = affine.to_json()
    return {"params": form["params"], "calibration": form.get("calibration")}
