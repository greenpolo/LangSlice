"""The refusals every tool shares, decided by the job's rules: unknown sections and the section rows
(the refusal itself is :class:`langslice.core.refusal.RefusedError`).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.part import Written
from langslice.core.stack.stack import Stack
from langslice.core.stack.stack import (
    unknown_sections as state_unknown_sections,
)

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord


PUT_BACK = (
    "Write the section a new deformation built on its linear placement (start='linear'), "
    "or write it a new placement, which clears the deformation."
)
"""How to leave a deformation that cannot be read: write another one, or a new placement."""


def unknown_sections(state: Stack, refs: object) -> RefusedError:
    """``NOT_FOUND`` for *refs* that name no section, with the valid filenames."""
    return RefusedError(RefusalCode.NOT_FOUND, **state_unknown_sections(state, refs))


def named_section(state: Stack, ref: object) -> SectionRecord:
    """The section *ref* names, else ``NOT_FOUND`` (:func:`unknown_sections`)."""
    record = state.resolve(ref)
    if record is None:
        raise unknown_sections(state, [str(ref)])
    return record


def named_sections(
    state: Stack, refs: Iterable[object], *, unique: bool = True
) -> list[SectionRecord]:
    """The sections *refs* name, in order; ``NOT_FOUND`` naming every unknown ref."""
    found: list[SectionRecord] = []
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


def refused_row(section_id: str, refusal: RefusedError) -> Written:
    """A refused section's row in a per-section answer: ``id``, ``status``, ``error``, facts."""
    if "id" in refusal.facts:
        return cast("Written", refusal.payload())
    return cast("Written", refusal.payload(section_id=section_id))
