"""emlddmm as a script calls it: ``langslice.engines.emlddmm`` and ``emlddmm_plane``."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langslice.core.plain import plain_numbers
from langslice.engines._shared.candidates import sections_of
from langslice.library.proposals import Failed, Proposals


@plain_numbers
def emlddmm(
    sections: Any,
    slot_um: float,
    *,
    section_image: str = "preprocessed",
    extra_images: Sequence[str] = (),
    atlas_image: str = "nissl",
    mask: str = "none",
    kernel_um: float = 500.0,
    warp_freedom: float = 10000.0,
    iterations: int = 100,
    sorting: dict[str, Any] | None = None,
    fit: str = "warp",
) -> Proposals:
    """emlddmm's joint fit of the placed *sections* (``slice_matching``: one
    3-D affine, each section's rigid motion in its plane and, with the warp,
    one 3-D warp), at their written transforms, proposed per section and not
    written (*slot_um* is the slot grid along the slicing axis: the section
    thickness, or about half the interval between neighbours). *fit* ``warp``
    holds each section's motion and proposes its cut of the warp as its
    deformation; ``transform`` fits the motions alone and proposes each as the
    section's transform (folded into the deformation of a section that holds
    one); ``both`` fits them together and proposes the whole map as the
    deformation. One fit over the whole stack, in this process; a section left
    out of the stack or whose answer is frozen is in ``.failed``."""
    from langslice.engines._emlddmm.call import stack_call
    from langslice.engines._emlddmm.landing import stack_proposals
    from langslice.engines._emlddmm.settings import Options
    from langslice.engines._emlddmm.stack import Ask
    from langslice.engines._shared import blocks

    held = sections_of(sections)
    ctx = held[0].context()
    names = list(dict.fromkeys(section.id for section in held))
    ask = Ask(
        names,
        float(slot_um),
        section_image,
        atlas_image,
        mask,
        need_transform=True,
        extra_images=blocks.extra_tuple(section_image, list(extra_images)),
    )
    with tempfile.TemporaryDirectory(prefix="langslice-emlddmm-") as folder:
        call = stack_call(
            ctx,
            Options(),
            ask,
            float(kernel_um),
            fit,
            float(warp_freedom),
            iterations,
            dict(sorting or {}),
            view=False,
            folder=Path(folder),
        )
        made, failed = stack_proposals(ctx, call)
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )


@plain_numbers
def emlddmm_plane(
    sections: Any,
    slot_um: float,
    *,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    iterations: int = 100,
) -> Proposals:
    """emlddmm's own stack fit with the plane free and no warp, from the
    *sections*' written placements, as position proposals not written: the
    stack's cutting angles and each section's position on them. Each proposal
    holds at the plane found (``proposal.at_position_mm``, and the stack's
    pair as ``proposal.at_angles``; ``proposal.picture()`` draws the section
    there); ``job.write(proposals, angles=proposals[0].at_angles)`` keeps it.
    *slot_um* is the slot grid along the slicing axis, as for
    :func:`emlddmm`. A gradient descent that ends where it began measured
    nothing: fits from angles either side that end together are the answer.
    One fit over the whole stack, in this process; a section left out of the
    stack is in ``.failed``."""
    from langslice.engines._emlddmm.plane import plane_proposals
    from langslice.engines._emlddmm.stack import Ask

    held = sections_of(sections)
    ask = Ask(
        list(dict.fromkeys(section.id for section in held)),
        float(slot_um),
        section_image,
        atlas_image,
        "none",
        need_transform=False,
    )
    made, failed = plane_proposals(held[0].context(), ask, iterations)
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )
