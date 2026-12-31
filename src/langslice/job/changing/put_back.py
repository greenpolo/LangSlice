"""Sections put back as a snapshot held them: where the fresh-eyes review's blind comparison
(:mod:`langslice.job.looking.compare`) preferred the section as it was before a fix."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.changing.positions import order_by_position
from langslice.job.looking.compare import placement, read_snapshot
from langslice.job.refusal import named_sections
from langslice.job.stack_files import stack_from_json

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.job.job import Job


def put_back(job: Job, snapshot_path: str | Path, sections: Sequence[str]) -> list[dict[str, Any]]:
    """Put each of *sections* back as the snapshot at *snapshot_path* held it (position, cutting
    angles, orientation, transform and deformation) as ONE write; the stack then runs in the
    order of the positions. One reply row per section; a section the snapshot does not hold,
    or whose deformation is no longer in the job folder, is its own row and the others are
    written. Refused, nothing written: ``BAD_ARGUMENT`` (no section, or one named twice),
    ``NOT_FOUND``.
    """
    if not sections:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "Name the sections to put back.")
    snapshot = read_snapshot(snapshot_path)
    with job.writing():
        named = named_sections(job.state, list(sections), unique=False)
        ids = [record.id for record in named]
        doubled = sorted({name for name in ids if ids.count(name) > 1})
        if doubled:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, duplicate_ids=doubled, message="Name each section once."
            )
        before = job.snapshot()
        rows: list[dict[str, Any]] = []
        written = False
        try:
            for record in named:
                try:
                    held = _held(job, record.id, snapshot.by_id(record.id))
                except RefusedError as refusal:
                    rows.append(refusal.payload(section_id=record.id))
                    continue
                fields = placement(held)
                changed = placement(record) != fields
                if changed:
                    restored = record.with_fields(fields)
                    for name in type(record).model_fields:
                        setattr(record, name, getattr(restored, name))
                written = written or changed
                rows.append(
                    {"id": record.id, "status": "ok"} | ({} if changed else {"unchanged": True})
                )
            if written:
                order_by_position(job)
        except BaseException:
            job.state.replace_with(stack_from_json(before))
            raise
        if written:
            job.commit()
        return rows


def _held(job: Job, section: str, held: SectionRecord | None) -> SectionRecord:
    """*held*, the snapshot's *section*, where it can be put back: ``NOT_FOUND`` when the
    snapshot holds no such section, ``IO_ERROR`` when its deformation left the job folder."""
    if held is None:
        raise RefusedError(RefusalCode.NOT_FOUND, f"The snapshot holds no section {section}.")
    deformation = held.deformation
    if (
        deformation is not None
        and not (job.layout.resolve(deformation.record or "") / "record.json").is_file()
    ):
        raise RefusedError(
            RefusalCode.IO_ERROR,
            f"The deformation {section} held in the snapshot is no longer in the job folder "
            f"({deformation.record}).",
        )
    return held
