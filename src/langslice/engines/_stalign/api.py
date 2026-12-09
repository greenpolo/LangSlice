"""STalign as a script calls it: ``langslice.engines.stalign``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langslice.core.plain import plain_numbers
from langslice.engines._shared.candidates import (
    sections_of,
)
from langslice.plugins.proposals import Failed, Proposals


@plain_numbers
def stalign(
    sections: Any,
    *,
    section_image: str = "preprocessed",
    extra_images: Sequence[str] = (),
    atlas_image: str = "nissl",
    kernel_um: float = 500.0,
    displacement_um: float = 94.0,
    sorting: dict[str, Any] | None = None,
    iterations: int = 2000,
) -> Proposals:
    """STalign's LDDMM on each section at its written placement, as
    deformation proposals not written (the ``stalign_lddmm`` tool's settings;
    its own EM sorting weights travel with each proposal). One section after
    another, in this process; a section that cannot be fitted is in
    ``.failed``."""
    from langslice.engines._stalign.landing import proposals
    from langslice.engines._stalign.settings import Options

    held = sections_of(sections)
    made, failed = proposals(
        held[0].context(),
        Options.from_config(None).machine,
        [section.id for section in held],
        section_image=section_image,
        extra_images=list(extra_images),
        atlas_image=atlas_image,
        kernel_um=kernel_um,
        fit="warp",
        displacement_um=displacement_um,
        sorting=dict(sorting or {}),
        iterations=iterations,
    )
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )
