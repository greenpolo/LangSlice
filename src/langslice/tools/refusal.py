"""The refusals every tool shares: unknown, frozen or busy sections, caps.

The refusal itself is the core's (:class:`langslice.core.refusal.Refused`,
its codes :class:`langslice.core.refusal.RefusalCode`); these are the ones
the job's rules decide, raised for a whole call or given as one section's
row of a per-section answer. A call naming more sections than its tool
takes is refused whole (:func:`check_section_count`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING, cast

from langslice.core.refusal import RefusalCode, Refused
from langslice.core.stack.part import Written
from langslice.core.stack.stack import Stack
from langslice.core.stack.stack import (
    unknown_sections as state_unknown_sections,
)

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.job.job import Job


PUT_BACK = (
    "Put the section back on another registration "
    "(job.write([job.section(name).history[n]])), or undo the step that applied it."
)
"""How to leave a deformation that cannot be read: another registration, or undo."""


def unknown_sections(state: Stack, refs: object) -> Refused:
    """``NOT_FOUND`` for *refs* that name no section: the refs, the
    valid filenames and the message saying sections are named by filename
    (:func:`langslice.core.stack.stack.unknown_sections`)."""
    return Refused(RefusalCode.NOT_FOUND, **state_unknown_sections(state, refs))


def named_section(state: Stack, ref: object) -> Section:
    """The section *ref* names, else ``NOT_FOUND`` (:func:`unknown_sections`)."""
    record = state.resolve(ref)
    if record is None:
        raise unknown_sections(state, [str(ref)])
    return record


def named_sections(state: Stack, refs: Iterable[object], *, unique: bool = True) -> list[Section]:
    """The sections *refs* name, in the order named.

    Parameters
    ----------
    state
        The stack whose sections the refs name.
    refs
        Filenames, or filenames without their extension.
    unique
        Whether a section named twice is listed once.

    Returns
    -------
    list of Section
        One per ref (one per section with *unique*).

    Raises
    ------
    Refused
        ``NOT_FOUND`` naming every ref that names no section
        (:func:`unknown_sections`).
    """
    found: list[Section] = []
    unknown: list[str] = []
    for ref in refs:
        record = state.resolve(ref)
        if record is None:
            unknown.append(str(ref))
        elif not unique or all(held.id != record.id for held in found):
            found.append(record)
    if unknown:
        raise unknown_sections(state, unknown)
    return found


def check_frozen(job: Job, section_ids: Collection[str], *properties: str) -> None:
    """Raise :class:`Refused` ``BUSY`` when background work is running
    on any of *section_ids* (:meth:`~langslice.job.job.Job.busy_refusal`), else
    ``FROZEN`` when a write to *properties* of any of them would change what
    the job froze: the whole call refuses, nothing written."""
    found = job.busy_refusal(section_ids) or job.frozen_refusal(section_ids, *properties)
    if found is not None:
        raise found


def section_refusal(
    job: Job,
    section_id: str,
    *properties: str,
) -> Refused | None:
    """Return one section's busy or frozen refusal (:func:`check_frozen`).

    Parameters
    ----------
    job
        The job whose background work and frozen properties decide.
    section_id
        The section's filename.
    *properties
        The properties the call would write.

    Returns
    -------
    Refused or None
        ``BUSY`` (``work``, ``message``) or ``FROZEN``
        (``properties``, ``message``); None when the section may be written.
    """
    refusal = job.busy_refusal([section_id]) or job.frozen_refusal([section_id], *properties)
    if refusal is None:
        return None
    named = "work" if "work" in refusal.facts else "properties"
    return Refused(refusal.code, **{named: refusal.facts[named]}, message=refusal.message)


def refused_row(section_id: str, refusal: Refused) -> Written:
    """Return a refused section's row in a per-section answer.

    Parameters
    ----------
    section_id
        The section's filename.
    refusal
        Why it was refused.

    Returns
    -------
    dict
        ``id``, ``status``, ``error``, then the facts; a refusal that names
        the section among its facts (the core's fit refusals) keeps its
        ``id`` where it stands.
    """
    if "id" in refusal.facts:
        return cast("Written", refusal.payload())
    return cast("Written", refusal.payload(section_id=section_id))
