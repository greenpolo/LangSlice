"""Damage marks: the atlas regions a section is missing, which the native fits leave out.

A section is damaged exactly when it has marked regions
(``Section.damaged_regions``). :func:`mark_damage` sets a section's regions
and note; the fits read them
(:func:`langslice.core.sections.damage.exclusions`). A host's note
(``inputs.damaged``, ``{filename: note}``) is the section's ``damage_note``
alone: it stays first in the note, and the agent marks the regions. A host
may also supply the regions themselves and freeze them (the ``damage``
property): then a change of them is refused. The
tool (:mod:`langslice.verbs.mark_damage`) adds its row and the picture of the
marked regions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from langslice.core.atlas.regions import has_sides
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.picture import Picture
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.damage import (
    checked_entries,
    damage_picture,
    side_pair_refusal,
)
from langslice.job.refusal import named_section

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


@dataclass(frozen=True)
class DamageRegions:
    """What :func:`mark_damage` did to one section."""

    id: str
    regions: list[str] = field(default_factory=list)
    note: str = ""
    damaged: bool = False
    by_user: bool = False
    written: bool = False
    pictures: list[Picture] = field(default_factory=list)
    render_failed: dict[str, str] | None = None

    @property
    def touched(self) -> list[str]:
        return [self.id] if self.written else []


def _user_note(job: Job, record: Section) -> str:
    """The note the host gave with its mark ("" for none, or no mark)."""
    marks = job.spec.inputs.get("damaged") or {}
    return str(marks.get(record.id) or "").strip() if record.id in job.host_damaged else ""


def _joined_note(user: str, agent: str) -> str:
    """The user's note, then the agent's (each once)."""
    parts = [text for text in (user, agent) if text]
    return "; ".join(dict.fromkeys(parts))


def mark_damage(
    job: Job,
    workspace: Workspace,
    section: object,
    regions: Sequence[str],
    note: str = "",
    *,
    picture_edge: int | None = None,
) -> DamageRegions:
    """Set *section*'s marked regions to *regions*, with *note*; one write.

    *regions* are atlas region entries (acronyms or ids, ``"<acronym>:left"``
    for one side), checked against the atlas and stored normalized
    (:func:`langslice.core.sections.damage.checked_entries`). They replace
    the section's regions; empty clears them and the agent's note. A note the
    host gave stays first, the agent's after it, and clearing leaves the host's
    note. The same mark again writes nothing (``written`` False).

    With *picture_edge* (its long edge), the result carries the picture
    of the marked regions on the section and on the atlas
    (:func:`langslice.core.sections.damage.damage_picture`); a picture that
    fails is ``render_failed``, the write standing.

    Refused (nothing written): ``NOT_FOUND`` (a section, a region);
    ``BAD_ARGUMENT`` (regions not a list, or a side that does not exist);
    ``PRECONDITION`` (a side on a sagittal stack, or a side the
    section's placement does not have: ``left``/``right`` where its midline runs
    horizontally, ``top``/``bottom`` where it runs vertically), and the other
    side refusals of :func:`langslice.core.atlas.regions.plane_sides`.
    """
    if isinstance(regions, (str, bytes)) or not isinstance(regions, Sequence):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message="regions must be a list of acronyms or ids",
        )
    atlas = cast("object", workspace.atlas)
    names = checked_entries(atlas, regions, job.state.plane)

    with job.writing():
        state = job.state
        record = named_section(state, section)
        if has_sides(names):
            sides = side_pair_refusal(state, workspace, record, names)
            if sides is not None:
                raise sides
        by_user = record.id in job.host_damaged
        user = _user_note(job, record)
        agent = str(note or "").strip() if names else ""
        after = (names, _joined_note(user, agent) if by_user else agent)
        written = after != (list(record.damaged_regions), record.damage_note)
        if written:
            before = job.snapshot()
            record.damaged_regions, record.damage_note = (
                list(after[0]),
                after[1],
            )
            job.commit(before)

        result = {
            "id": record.id,
            "regions": list(record.damaged_regions),
            "note": record.damage_note,
            "damaged": record.damaged,
            "by_user": by_user,
            "written": written,
        }
    drawn: list[Picture] = []
    failed: dict[str, str] | None = None
    if picture_edge is not None and record.damaged_regions:
        try:
            drawn = [
                damage_picture(
                    workspace,
                    state,
                    record,
                    store=job.deformations,
                    long_edge=picture_edge,
                )
            ]
        except RefusedError as refusal:
            failed = {"error": refusal.code, "message": str(refusal)}
        except IMAGE_FAILURES as exc:
            failed = {
                "error": RefusalCode.IO_ERROR,
                "message": f"{exc}; check the section file opens, then try again.",
            }
    return DamageRegions(**result, pictures=drawn, render_failed=failed)
