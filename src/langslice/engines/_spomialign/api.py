"""SPOmiAlign as a script calls it: ``langslice.engines.spomialign``."""

from __future__ import annotations

from typing import Any

from langslice.core.plain import plain_numbers
from langslice.engines._shared.candidates import (
    for_section,
    section_mask,
    sections_of,
)
from langslice.library.proposals import Failed, Proposals


@plain_numbers
def spomialign(
    sections: Any,
    *,
    fit: str = "transform",
    rigid: bool = False,
    mask: Any = None,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    smoothness_um: float = 150.0,
    matches: int = 5000,
) -> Proposals:
    """SPOmiAlign (feature matching with RoMa) on each section at its written
    placement, every section in one model load, as proposals not written:
    ``fit`` ``transform`` (an affine, or a rigid one with *rigid*) or ``warp``
    (a deformation on the section's linear placement, or on the deformation it
    holds). *mask* is a ``SectionMask`` or a fit-grid array (1 compared), or
    a dict of them by section id; matches outside it are dropped. The rest
    are the matcher's settings."""
    from langslice.engines._spomialign.landing import proposals
    from langslice.engines._spomialign.settings import Options

    held = sections_of(sections)
    weights = {
        section.id: own
        for section in held
        if (own := section_mask(for_section(mask, section), section)[1]) is not None
    }
    made, failed = proposals(
        held[0].context(),
        Options(),
        [section.id for section in held],
        fit=fit,
        rigid=rigid,
        section_image=section_image,
        atlas_image=atlas_image,
        mask="none",
        smoothness_um=smoothness_um,
        matches=matches,
        weights=weights or None,
    )
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )
