"""Sections put back as a snapshot held them: where the fresh-eyes review's blind comparison
(:mod:`langslice.job.looking.compare`) preferred the section as it was before a fix."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from langslice.core.refusal import RefusedError
from langslice.core.stack.deformable_record import RECORD_FILE
from langslice.core.stack.record_store import folder_name
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import named_sections
from langslice.job.changing.positions import order_by_position
from langslice.job.looking.compare import placement, read_snapshot

if TYPE_CHECKING:
    from langslice.job.job import Job


@dataclass(frozen=True)
class PutBack:
    """A section put back as the snapshot held it; *unchanged* when it already was."""

    id: str
    unchanged: bool = False


@dataclass(frozen=True)
class NotPutBack:
    """A section left as it stands, and why."""

    id: str
    refusal: RefusedError


def put_back(
    job: Job, snapshot_path: str | Path, sections: Sequence[str]
) -> list[PutBack | NotPutBack]:
    """Put each of *sections* back as the snapshot at *snapshot_path* held it (position, cutting
    angles, orientation, transform and deformation) as ONE write; the stack then runs in the
    order of the positions. One row per section; a section the snapshot does not hold, or
    whose deformation is no longer in the job folder, is a :class:`NotPutBack` and the others
    are written. Refused, nothing written: no section, one named twice, or no such section.
    """
    if not sections:
        raise RefusedError("Name the sections to put back.")
    snapshot = read_snapshot(snapshot_path, job.layout.folder)
    with job.writing():
        named = named_sections(job.state, list(sections), unique=False)
        ids = [record.id for record in named]
        doubled = sorted({name for name in ids if ids.count(name) > 1})
        if doubled:
            raise RefusedError(duplicate_ids=doubled, message="Name each section once.")
        rows: list[PutBack | NotPutBack] = []
        written = False
        for record in named:
            try:
                held = _held(job, record.id, snapshot.by_id(record.id))
            except RefusedError as refusal:
                rows.append(NotPutBack(record.id, refusal))
                continue
            fields = placement(held)
            changed = placement(record) != fields
            if changed:
                restored = SectionRecord.from_json({**record.to_json(), **fields})
                for name in type(record).model_fields:
                    setattr(record, name, getattr(restored, name))
            written = written or changed
            rows.append(PutBack(record.id, unchanged=not changed))
        if written:
            order_by_position(job)
        if written:
            job.commit()
        return rows


def _held(job: Job, section: str, held: SectionRecord | None) -> SectionRecord:
    """*held*, the snapshot's *section*, where it can be put back: Refused when the
    snapshot holds no such section, refused when its deformation left the job folder."""
    if held is None:
        raise RefusedError(f"The snapshot holds no section {section}.")
    deformation = held.deformation
    if deformation is None:
        return held
    folder = job.layout.deformable_dir(section) / folder_name(deformation.key)
    if not (folder / RECORD_FILE).is_file():
        raise RefusedError(
            f"The deformation {section} held in the snapshot is no longer in the job folder "
            f"({job.layout.relative(folder)}).",
        )
    return held
