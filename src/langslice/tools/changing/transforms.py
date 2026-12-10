"""The in-plane transform: its stored record and its write.

Every stored transform has one shape (``Section.transform``): ``kind``
(``interactive``, ``elastix``, or the host's), ``params`` (the six normalized
numbers on the section's working frame, the exact map,
:mod:`langslice.core.geometry.affine`), ``physical`` (the same map as the knobs
about a pivot in canvas fractions), the ``calibration`` it was drawn with, and
``mirrored``. :func:`transform_record` builds it from knobs; :func:`set_transforms` writes any
number of them as one undo step (what ``job.write`` makes of a script's
transform proposals).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from langslice.core.refusal import RefusalCode, Refused
from langslice.core.stack.affine import PhysicalAffine, StoredAffine
from langslice.tools.refusal import (
    check_frozen,
    unknown_sections,
)

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.job.job import Job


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
