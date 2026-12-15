"""The in-plane transform: its stored record and its write."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from langslice.core.stack.affine import StoredAffine
from langslice.job.refusal import unknown_sections

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.job.job import Job


def set_transforms(job: Job, transforms: Mapping[str, StoredAffine]) -> list[str]:
    """Write each ``{section id: transform record}`` as ONE write.

    The record replaces the section's transform whole. Returns
    the ids written; nothing is committed for an empty mapping.
    """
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
