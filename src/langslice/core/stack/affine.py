"""A section's in-plane affine, as the stack stores it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langslice.core.stack.part import Flag, Number, Object, Part, Point, omitted


class PhysicalAffine(Part):
    """Hold an affine as rotation, two scales, shear and shift about a pivot.

    The five affine parameters the alignment tools take, plus the shear they cannot set.
    Every affine LangSlice makes gives all of them; a host's transform may
    give some, and an affine parameter it leaves out is None. Rotation is in degrees,
    counter-clockwise on the picture; scales are 1 for none; shifts are in
    millimetres of the section; shear is 0 for none; *pivot* is the rotation
    and scale centre as ``(x, y)`` canvas fractions. Other keys a host's affine parameters
    carried are kept as they came.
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

    *section_um_per_px* is micrometres per working-frame pixel (None for an
    imported placement of a section without a pixel size); *source* where the
    scale came from.
    """

    section_um_per_px: Number | None = None
    source: str


class FitRegions(Part):
    """The regions an affine fit used alone (*include*, empty for all) or left out (*exclude*)."""

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()


class StoredAffine(Part):
    """Hold a section's in-plane affine, whatever made it.

    Parameters
    ----------
    kind
        What made it: ``elastix``, ``interactive``, ``host``, ``imported``, a
        script's label; None for a host's transform that does not say.
    params
        The six normalized numbers ``[a, b, tx, c, d, ty]``.
    physical
        The same affine as affine parameters; None when supplied as numbers only.
    calibration
        The scale the affine parameters' millimetres are measured at; None without affine
        parameters.
    mirrored
        Whether the 2 x 2 part has a negative determinant; None if not said.
    note
        The maker's note.
    in_plane
        An imported placement's six numbers read on its render (rotation,
        scales, shear); None for every other kind.
    regions
        The regions an Elastix fit was restricted to; None when it used all.
    fit_atlas
        The atlas image an Elastix fit read, when not the template.
    fit_images
        The section images the fit read, when not ``preprocessed`` alone; None
        for a transform no fit made.
    orientation
        A host's record of the orientation its affine was made at, which must
        match the section's (``flip``, ``rotation_deg``).
    fit
        The settings a script's native fit ran at (its engine, version,
        runtime, the call's settings and the method's plain parameters,
        :func:`plain_parameters`); None for any other transform.
    stale
        A host's mark that the affine no longer holds.
    """

    kind: str | None = omitted()
    params: tuple[Number, ...]
    physical: PhysicalAffine | None = omitted()
    calibration: Calibration | None = omitted()
    mirrored: Flag | None = omitted()
    note: str | None = omitted()
    in_plane: Object | None = omitted()
    regions: FitRegions | None = omitted()
    fit_atlas: str | None = omitted()
    fit_images: tuple[str, ...] | None = omitted()
    orientation: Object | None = omitted()
    stale: Flag | None = omitted()
    fit: Object | None = omitted()

    def arranged(self, data: dict[str, Any]) -> dict[str, Any]:
        """Write an imported affine's render reading and ``mirrored`` before its calibration."""
        if self.in_plane is None:
            return data
        first = ("kind", "params", "physical", "in_plane", "mirrored", "calibration")
        placed = {key: data[key] for key in first if key in data}
        return {**placed, **{key: value for key, value in data.items() if key not in placed}}


def plain_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """The entries of a method's *parameters* a person reads: numbers, words and flat lists of
    them (Elastix's metrics, the weights, the seed). A parameter map or a nested record (each
    several kilobytes) is left out: nothing reads it back, and it would fill every print of the
    affine."""
    return {
        key: value
        for key, value in parameters.items()
        if _plain(value)
        or (isinstance(value, list | tuple) and all(_plain(item) for item in value))
    }


def _plain(value: object) -> bool:
    return value is None or isinstance(value, str | int | float | bool)


def fit_images_read(images: Sequence[str]) -> tuple[str, ...] | None:
    """``fit_images`` for a fit that read *images*: None for none or ``preprocessed`` alone."""
    held = tuple(dict.fromkeys(str(name) for name in images))
    return None if held in ((), ("preprocessed",)) else held


def affine_fields(affine: StoredAffine | None, keys: Sequence[str]) -> dict[str, Any]:
    """Return *keys* of a stored affine's JSON form, null where unset."""
    form = {} if affine is None else affine.to_json()
    return {key: form.get(key) for key in keys}
