"""A section's history: the registrations written to it, oldest first.

Every write numbers the registration it leaves on each section it changes
(orientation, transform and deformation together;
:mod:`langslice.job.steps.history`). ``section.history`` lists them as
:class:`Registration` entries, and ``job.write([entry])`` puts one back, as any
proposal is written: one undo step, the job's frozen properties kept, a
deformation fitted at another position or cutting angles refused
(``STALE_INPUT``). ``section.undo()`` writes the entry before the one the
section holds, so undoing one section never reverts work that landed on
another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langslice.job.job import Job


@dataclass(frozen=True)
class Registration:
    """One registration a section held.

    Attributes
    ----------
    id
        The section's filename.
    number
        Its number in the section's history, from 1.
    by
        The tool that wrote it (``script`` for a script's write).
    at
        When it was written; empty for one LangSlice found.
    transform, deformation
        Its in-plane transform and deformation as ``status`` names them;
        empty when it had none.
    held
        Whether the section holds it now.
    not_here
        Why it cannot be put back as the section stands; empty when it can.
    pictures
        The numbers of the pictures its write saved (``zoom`` takes them).
    """

    id: str
    number: int
    by: str
    at: str = ""
    transform: dict[str, Any] = field(default_factory=dict[str, Any])
    deformation: dict[str, Any] = field(default_factory=dict[str, Any])
    held: bool = False
    not_here: str = ""
    pictures: tuple[int, ...] = ()


def history(job: Job, section: str) -> tuple[Registration, ...]:
    """The registrations *section* held, oldest first; the one it holds now
    is numbered when it never was (which writes no state)."""
    from langslice.tools.changing.registrations import listing

    listed = listing(job, section)
    return tuple(
        Registration(
            id=listed.id,
            number=int(row["registration"]),
            by=str(row["by"]),
            at=str(row.get("at") or ""),
            transform=dict(row.get("transform") or {}),
            deformation=dict(row.get("deformation") or {}),
            held=bool(row.get("held")),
            not_here=str(row.get("not_here") or ""),
            pictures=tuple(int(n) for n in row.get("pictures") or ()),
        )
        for row in listed.rows
    )


def previous(entries: tuple[Registration, ...]) -> Registration | None:
    """The entry before the one held: what ``section.undo()`` writes."""
    held = [at for at, entry in enumerate(entries) if entry.held]
    if not held or held[0] == 0:
        return None
    return entries[held[0] - 1]


def written_back(job: Job, entries: list[Registration]) -> list[dict[str, Any]]:
    """Put *entries* back (the caller holds the write); one row per entry."""
    from langslice.tools.changing.registrations import restore

    done = restore(job, [{"id": entry.id, "registration": entry.number} for entry in entries])
    rows: list[dict[str, Any]] = []
    for row in done.rows:
        if row.refusal is not None:
            rows.append(row.refusal.payload(section_id=row.id))
        else:
            rows.append(
                {"id": row.id, "status": "ok", "registration": row.registration}
                | ({} if row.written else {"unchanged": True})
            )
    return rows
