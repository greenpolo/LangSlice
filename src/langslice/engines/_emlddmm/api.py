"""emlddmm as a script calls it: ``langslice.engines.emlddmm`` and ``emlddmm_plane``."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._shared.candidates import mask_for, section_mask, sections_of
from langslice.library.proposals import Failed, Proposals


@plain_numbers
def emlddmm(
    sections: Any,
    slot_um: float,
    *,
    section_image: str = "preprocessed",
    extra_images: Sequence[str] = (),
    atlas_image: str = "nissl",
    mask: Any = None,
    kernel_um: float = 500.0,
    warp_freedom: float = 10000.0,
    iterations: int = 100,
    match_sd: float | None = None,
    background_sd: float | None = None,
    artifact_sd: float | None = None,
    background_mean: float | None = None,
    artifact_mean: float | None = None,
    fit: str = "warp",
    out_of_plane: bool = False,
    plane: str = "held",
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
    deformation. *out_of_plane* lets the warp move points along the slicing
    axis too (emlddmm's default); each section keeps the part in its plane,
    and ``proposal.meta["off_plane_um"]`` says how far the map lies off it.
    *plane* ``held`` keeps the stack's plane (``lock_slice_axis``); ``free``
    fits it too, with ``fit`` ``both``: each proposal is the section's map on
    the stack's found plane, a deformation held there (``at_position_mm``,
    ``at_angles``) that moves the section when written (the stack's angles go
    in the same ``job.write(..., angles=)``). *mask* weights each section's
    pixels in the fit (a ``SectionMask`` or a fit-grid array, bool or 0..1; a
    dict ``{section id: mask}`` gives each section its own); None weights
    every pixel alike. *match_sd*, *background_sd*, *artifact_sd*,
    *background_mean* and *artifact_mean* set emlddmm's pixel classes
    (``sigmaM``, ``sigmaB``, ``sigmaA``, ``muB``, ``muA``; None is its own).
    One fit over the whole stack, in this process; a
    section left out of the stack is in ``.failed``."""
    from langslice.engines._emlddmm.call import stack_call
    from langslice.engines._emlddmm.landing import stack_proposals
    from langslice.engines._emlddmm.settings import Options
    from langslice.engines._emlddmm.stack import Ask
    from langslice.engines._shared import blocks
    from langslice.engines._shared.sorting import Sorting

    held = sections_of(sections)
    ctx = held[0].context()
    sorting = Sorting(match_sd, background_sd, artifact_sd, background_mean, artifact_mean)
    names = list(dict.fromkeys(section.id for section in held))
    weights = {
        section.id: given
        for section in held
        if (given := section_mask(mask_for(mask, section), section)[1]) is not None
    }
    ask = Ask(
        names,
        float(slot_um),
        section_image,
        atlas_image,
        need_transform=True,
        extra_images=blocks.extra_tuple(section_image, list(extra_images)),
        masks=weights,
    )
    if plane not in ("held", "free"):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"plane is 'held' or 'free'; got {plane!r}")
    if plane == "free":
        from langslice.engines._emlddmm.plane import free_plane_proposals

        if fit != "both":
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "plane 'free' fits the plane, each section's motion and the warp together: "
                "fit is 'both'",
            )
        made, failed = free_plane_proposals(
            ctx,
            ask,
            kernel_um=float(kernel_um),
            warp_freedom=float(warp_freedom),
            iterations=iterations,
            sorting=sorting,
            out_of_plane=bool(out_of_plane),
        )
        return Proposals(
            tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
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
            sorting,
            view=False,
            folder=Path(folder),
            out_of_plane=bool(out_of_plane),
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
        need_transform=False,
    )
    made, failed = plane_proposals(held[0].context(), ask, iterations)
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )
