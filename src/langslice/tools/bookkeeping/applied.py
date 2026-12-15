"""A section's applied deformation record, for ``library/section.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langslice.job.exports.exporter import applied_warp

if TYPE_CHECKING:
    from langslice.core.fits.deformable.record import DeformableRecord
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.job.job import Job


def applied_record(job: Job, state: Stack, record: Section) -> DeformableRecord | None:
    """The section's applied deformation record (None: linear);
    ``ValueError`` when one is applied but cannot be read
    (:func:`langslice.job.exports.exporter.applied_warp`)."""
    return applied_warp(job, state, record)[0]
