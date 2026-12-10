"""The in-plane transform: its stored record, its write, interactive_transform.

Every stored transform has one shape (``Section.transform``): ``kind``
(``interactive``, ``elastix``, or the host's), ``params`` (the six normalized
numbers on the section's working frame, the exact map,
:mod:`langslice.core.geometry.affine`), ``physical`` (the same map as the knobs
about a pivot in canvas fractions), the ``calibration`` it was drawn with, and
``mirrored``. :func:`transform_record` builds it from knobs (an Elastix fit's
is ``engines._elastix.tool.fit_transform``); :func:`set_transforms` writes any
number of them as one undo step. :func:`interactive_transform` sets
orientations and knobs; the tool's function (``interactive_transform_tool``)
adds its rows and the picture of each section written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.fits.affine import physical_decomposition
from langslice.core.geometry.affine import normalized_physical_affine
from langslice.core.jsonable import JsonObject
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.stack.affine import Calibration, PhysicalAffine, StoredAffine
from langslice.core.stack.json_reads import flag_at
from langslice.tools.refusal import (
    check_frozen,
    unknown_sections,
)

if TYPE_CHECKING:
    from langslice.core.pictures.placement import Staged
    from langslice.core.stack.section import Section
    from langslice.job.job import Job


def transform_record(
    *,
    size: tuple[int, int],
    um_per_px: float,
    calibration: Mapping[str, Any],
    pivot: tuple[float, float] | None,
    pivot_frac: Sequence[float],
    knobs: Mapping[str, float],
) -> StoredAffine:
    """The stored record of a transform given as knobs (``interactive_transform``).

    *size* and *um_per_px* are the section's working frame and its calibration;
    *pivot* is the rotation/scale centre on that frame (None: its centre) and
    *pivot_frac* the same point as canvas fractions, which the record keeps
    beside the knobs. *knobs* are ``rotation_deg``, ``scale_x``, ``scale_y``,
    ``translate_x_mm``, ``translate_y_mm`` and ``shear``
    (:func:`langslice.core.geometry.affine.decompose_affine`'s; may be left
    out: none); the record's ``physical`` lists all six, so a tweak that copies
    a fit's knobs, shear included, keeps the fit's map.
    """
    knobs = {**knobs, "shear": knobs.get("shear", 0.0)}
    six = normalized_physical_affine(size=size, um_per_px=um_per_px, pivot=pivot, **knobs)
    pivot_at = (pivot_frac[0], pivot_frac[1])
    physical = PhysicalAffine(**knobs, pivot=pivot_at)
    scale = Calibration.from_json(cast("JsonObject", calibration))
    decomposed = cast("JsonObject", physical_decomposition(six, size))
    mirrored = flag_at(decomposed, "mirrored")
    return StoredAffine(
        kind="interactive",
        params=tuple(six),
        physical=physical,
        calibration=scale,
        mirrored=mirrored,
        note="",
    )


def same_transform(held: StoredAffine | None, new: StoredAffine) -> bool:
    """Whether *new* is the transform already held, its note aside.

    The same numbers again are a look, not a write: no undo step for it.
    """
    return held is not None and held.model_copy(update={"note": ""}) == new.model_copy(
        update={"note": ""}
    )


def physical_knobs(transform: StoredAffine | None) -> PhysicalAffine:
    """Return a stored transform's knobs; none set without a transform.

    Parameters
    ----------
    transform
        The stored transform, or None.

    Returns
    -------
    PhysicalAffine
        Its knobs about its pivot.
    """
    if transform is None or transform.physical is None:
        return PhysicalAffine()
    return transform.physical


def det_sign(transform: StoredAffine | None) -> int:
    """The sign (1, -1, or 0 for a transform with none to read) of a stored
    transform's 2x2 determinant: positive keeps the section's handedness in
    the frame its orientation sets, negative turns it over."""
    numbers = () if transform is None else transform.params
    params = np.asarray(numbers, dtype=float)
    if params.shape != (6,) or not np.isfinite(params).all():
        return 0
    det = params[0] * params[4] - params[1] * params[3]
    return 1 if det > 0 else -1 if det < 0 else 0


def reverses_orientation(record: Section, transform: StoredAffine) -> bool:
    """Whether writing *transform* on *record* would turn the section over,
    which its orientation, when frozen, forbids: its determinant's sign
    differs from the sign of the transform it replaces (a supplied transform
    may carry a mirror of its own; a section with none is unmirrored)."""
    held = det_sign(record.transform) or 1
    return det_sign(transform) != held


def mirror_message(name: str) -> str:
    """Return why a transform that would mirror section *name* is refused.

    Parameters
    ----------
    name
        The section's filename.

    Returns
    -------
    str
        The refusal's message: its orientation is frozen.
    """
    return (
        f"This transform would mirror {name}, which changes its orientation; the "
        "orientation is frozen there, so the transform has to keep the section's "
        "handedness."
    )


def set_transforms(job: Job, transforms: Mapping[str, StoredAffine]) -> list[str]:
    """Write each ``{section id: transform record}`` as ONE undo step.

    The record replaces the section's transform whole. A section whose affine
    is frozen is refused (:class:`Refused` ``FROZEN``, nothing written), and so
    is a transform that would turn over a section whose orientation is frozen
    (:func:`reverses_orientation`). Returns the ids written; nothing is
    committed for an empty mapping.
    """
    check_frozen(job, list(transforms), "affine")
    for name, transform in transforms.items():
        record = job.state.by_id(name)
        if (
            record is not None
            and "orientation" in job.spec.frozen_for(name)
            and reverses_orientation(record, transform)
        ):
            raise Refused(
                RefusalCode.FROZEN,
                ids=[name],
                properties=["orientation"],
                message=mirror_message(name),
            )
    with job.writing():
        records: list[Section] = []
        for name in transforms:
            record = job.state.by_id(name)
            if record is None:
                raise unknown_sections(job.state, [name])
            records.append(record)
        if not records:
            return []
        before = job.snapshot()
        for record in records:
            record.transform = transforms[record.id]
        job.commit(before)
        return [record.id for record in records]


@dataclass(frozen=True)
class Adjustment:
    """One ``interactive_transform`` entry: what it set, or why not."""

    refusal: Refused | None = None
    staged: Staged | None = None
    previous: StoredAffine | None = None
    transform: StoredAffine | None = None
    written: bool = False
    id: str = ""
    orientation: dict[str, Any] | None = None
    kept: dict[str, float] | None = None

    @property
    def message(self) -> str:
        """The reply's line when the orientation changed under a stored transform."""
        if not self.kept:
            return ""
        return (
            "The orientation changed. The knob values were kept as they were; the "
            "transform was rebuilt on the new orientation, so the picture moved."
        )


@dataclass(frozen=True)
class Adjusted:
    """What :func:`interactive_transform` did: one :class:`Adjustment` per
    entry, in order, and the sections written."""

    entries: list[Adjustment] = field(default_factory=list)
    written: list[str] = field(default_factory=list)


_ENTRY = "Each entry is an object: the section's id and what to change."
_ROTATIONS = "rotate_quarter is 0, 90, 180 or 270."
KNOB_DEFAULTS: dict[str, float] = {
    "rotation_deg": 0.0,
    "scale_x": 1.0,
    "scale_y": 1.0,
    "translate_x_mm": 0.0,
    "translate_y_mm": 0.0,
    "shear": 0.0,
}
