"""Damage marks: the atlas regions a section is missing, which the native fits leave out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langslice.core.atlas.regions import has_sides
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.picture import Picture
from langslice.core.refusal import RefusedError
from langslice.core.sections.damage import (
    checked_entries,
    damage_picture,
    side_pair_refusal,
)
from langslice.core.stack.stack import named_section

if TYPE_CHECKING:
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
    render_failed: str | None = None

    @property
    def touched(self) -> list[str]:
        return [self.id] if self.written else []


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

    *regions* are atlas region entries (acronyms or ids, ``"<acronym>:left"`` for one side),
    checked against the atlas and stored normalized. They replace the section's regions; empty
    clears them and the agent's note. A note the host gave stays first, the agent's after it,
    and clearing leaves the host's note. The same mark again writes nothing (``written`` False).

    With *picture_edge* (its long edge), the result carries the picture of the marked regions on
    the section and on the atlas; a picture that fails is ``render_failed``, the write standing.

    Refused (nothing written): no such section or region; regions not a list, or a side that
    does not exist; a side on a sagittal stack, or
    a side the section's placement does not have: ``left``/``right`` where its midline runs
    horizontally, ``top``/``bottom`` where it runs vertically), and the other side refusals of
    :func:`langslice.core.atlas.regions.plane_sides`.
    """
    if isinstance(regions, (str, bytes)) or not isinstance(regions, Sequence):
        raise RefusedError(
            message="regions must be a list of acronyms or ids",
        )
    names = checked_entries(workspace.atlas, regions, job.state.plane)

    with job.writing():
        state = job.state
        record = named_section(state, section)
        if has_sides(names):
            sides = side_pair_refusal(state, workspace, record, names)
            if sides is not None:
                raise sides
        by_user = record.id in job.host_damaged
        agent = str(note or "").strip() if names else ""
        user = str((job.spec.inputs.get("damaged") or {}).get(record.id) or "").strip()
        joined = "; ".join(dict.fromkeys(text for text in (user, agent) if text))
        after = (names, joined if by_user else agent)
        written = after != (list(record.damaged_regions), record.damage_note)
        if written:
            record.damaged_regions, record.damage_note = list(after[0]), after[1]
            job.commit()
        marked = list(record.damaged_regions)
        kept_note = record.damage_note
        damaged = record.damaged
    drawn: list[Picture] = []
    failed: str | None = None
    if picture_edge is not None and marked:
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
            failed = str(refusal)
        except IMAGE_FAILURES as exc:
            failed = f"{exc}; check the section file opens, then try again."
    return DamageRegions(
        id=record.id,
        regions=marked,
        note=kept_note,
        damaged=damaged,
        by_user=by_user,
        written=written,
        pictures=drawn,
        render_failed=failed,
    )
