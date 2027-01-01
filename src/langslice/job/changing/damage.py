"""Damage marks: the atlas regions a section is missing, which the native fits leave out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langslice.core.atlas.regions import HEMISPHERES, has_sides, split_side
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.picture import Picture
from langslice.core.refusal import RefusedError
from langslice.core.sections.damage import (
    checked_entries,
    damage_picture,
    hemispheres_shown,
    side_pair_refusal,
)
from langslice.core.stack.stack import named_section

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


@dataclass(frozen=True)
class DamageRegions:
    """What :func:`mark_damage` did to one section; ``shown_as`` the half of the section's
    picture each mark on one of the animal's hemispheres lies on now (``"CTX:left"`` to
    ``"shown_right"``); a mark that names a half of the picture has no entry."""

    id: str
    regions: list[str] = field(default_factory=list)
    shown_as: dict[str, str] = field(default_factory=dict[str, str])
    note: str = ""
    damaged: bool = False
    by_user: bool = False
    written: bool = False
    pictures: list[Picture] = field(default_factory=list)
    render_failed: str | None = None


def mark_damage(
    job: Job,
    workspace: Workspace,
    section: str,
    regions: Sequence[str],
    note: str,
    *,
    picture_edge: int,
) -> DamageRegions:
    """Set *section*'s marked regions to *regions* (atlas acronyms or ids, ``"<acronym>:left"``
    for one side; empty clears them) with *note*, as one write; a host's note stays first. The
    result carries the marked regions' picture at *picture_edge* (``render_failed`` when it
    fails, the write standing). Refused, nothing written, for an unknown section, region or
    side, or a side the section's placement does not have."""
    names = checked_entries(workspace.atlas, regions, job.state.plane)
    with job.writing():
        state = job.state
        record = named_section(state, section)
        if has_sides(names):
            sides = side_pair_refusal(state, workspace, record, names)
            if sides is not None:
                raise sides
        by_user = record.id in job.host_damaged
        agent = note.strip() if names else ""
        user = (job.spec.inputs.damaged or {}).get(record.id, "").strip()
        joined = "; ".join(dict.fromkeys(text for text in (user, agent) if text))
        after = (names, joined if by_user else agent)
        written = after != (list(record.damaged_regions), record.damage_note)
        if written:
            record.damaged_regions, record.damage_note = list(after[0]), after[1]
            job.commit()
    halves = (
        hemispheres_shown(state, workspace, record) if has_sides(record.damaged_regions) else {}
    )
    shown_as: dict[str, str] = {}
    for entry in record.damaged_regions:
        side = split_side(entry)[1]
        if side in HEMISPHERES and side in halves:
            shown_as[entry] = halves[side]
    drawn: list[Picture] = []
    failed: str | None = None
    if record.damaged_regions:
        try:
            drawn = [
                damage_picture(
                    workspace, state, record, store=job.deformations, long_edge=picture_edge
                )
            ]
        except RefusedError as refusal:
            failed = str(refusal)
        except IMAGE_FAILURES as exc:
            failed = f"{exc}; check the section file opens, then try again."
    return DamageRegions(
        id=record.id,
        regions=list(record.damaged_regions),
        shown_as=shown_as,
        note=record.damage_note,
        damaged=record.damaged,
        by_user=by_user,
        written=written,
        pictures=drawn,
        render_failed=failed,
    )
