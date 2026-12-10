"""DeepSlice as a script calls it: ``langslice.engines.deepslice``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langslice.core.plain import plain_numbers
from langslice.engines._shared.candidates import sections_of
from langslice.library.proposals import Failed, Proposals


@plain_numbers
def deepslice(
    sections: Any,
    *,
    order: Sequence[str] = (),
    bad_sections: Sequence[str] | None = None,
) -> Proposals:
    """DeepSlice's answer for *sections*, as proposals not written: each holds at DeepSlice's plane
    (``proposal.at_position_mm`` and the stack's voted ``at_angles``) and is
    the section's in-plane transform read there, or its position alone where
    the affine is frozen. Keep the plane by writing ``section.placed_at``
    with that position. One run over all of them, in this process; a section
    DeepSlice placed nowhere is in ``.failed``. *order* lists every section
    anterior to posterior when the cutting order is known; *bad_sections*
    are left out of DeepSlice's vote (None: those with marked damage)."""
    from langslice.engines._deepslice.proposing import Options, proposals

    held = sections_of(sections)
    made, failed = proposals(
        held[0].context(),
        Options(),
        [section.id for section in held],
        list(order),
        None if bad_sections is None else list(bad_sections),
    )
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )
