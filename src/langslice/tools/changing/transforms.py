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

from langslice.core.stack.affine import PhysicalAffine, StoredAffine
from langslice.tools.refusal import (
    check_busy,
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


def set_transforms(job: Job, transforms: Mapping[str, StoredAffine]) -> list[str]:
    """Write each ``{section id: transform record}`` as ONE undo step.

    The record replaces the section's transform whole. A section background
    work holds is refused (:class:`RefusedError` ``BUSY``, nothing written). Returns
    the ids written; nothing is committed for an empty mapping.
    """
    check_busy(job, list(transforms))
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
