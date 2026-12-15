"""One emlddmm stack fit, checked and built: what ``langslice.engines.emlddmm`` runs."""

from __future__ import annotations

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.emlddmm_fit.landing import StackCall
from langslice.engines.emlddmm_fit.run import (
    atlas_extent_um,
    build_request,
    chosen_settings,
    lattice_of,
    route_of,
    schedule_of,
)
from langslice.engines.emlddmm_fit.settings import (
    FITS,
    Options,
    check_iterations,
)
from langslice.engines.emlddmm_fit.stack import Ask, build_stack
from langslice.engines.sorting import Sorting
from langslice.job.context import ToolContext


def stack_call(
    ctx: ToolContext,
    options: Options,
    ask: Ask,
    kernel_um: float,
    fit: str,
    warp_freedom: float,
    iterations: int,
    sorting: Sorting,
    view: bool,
    out_of_plane: bool = False,
) -> StackCall:
    """One stack fit, checked and built: the stack, the engine's request and the landing."""
    if fit not in FITS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}"
        )
    rigid, warp = fit in ("transform", "both"), fit in ("warp", "both")
    steps = check_iterations(iterations)
    options = options.resolved()
    stack = build_stack(ctx, options, ask)
    schedule = schedule_of(
        stack,
        steps,
        kernel_um,
        warp_freedom,
        rigid=rigid,
        warp=warp,
        atlas_extent=atlas_extent_um(ctx),
    )
    lattices = [lattice_of(placed) for placed in stack.sections]
    request = build_request(
        options,
        ctx,
        stack,
        schedule,
        sorting=sorting,
        mode="stack",
        read_warp=warp,
        points=tuple(lattice.points for lattice in lattices),
        out_of_plane=out_of_plane,
    )
    settings = {
        "section_image": ask.section_image,
        **({"extra_images": list(ask.extra_images)} if ask.extra_images else {}),
        "atlas_image": ask.atlas_image,
        "kernel_um": kernel_um,
        "fit": fit,
        "slot_um": ask.slot_um,
        "warp_freedom": warp_freedom,
        "iterations": int(iterations),
        "sorting": sorting.given(),
        **({"out_of_plane": True} if out_of_plane else {}),
    }
    call = StackCall(
        options=options,
        stack=stack,
        request=request,
        lattices=lattices,
        settings=settings,
        asked={"sections": ask.names, **settings, "view": view},
        chosen=chosen_settings(stack, options, schedule),
        routes={
            placed.id: route_of(placed.section.view, rigid=rigid, warp=warp)
            for placed in stack.sections
        },
        digests={placed.id: placed.section.digest for placed in stack.sections},
        rigid=rigid,
        warp=warp,
        view=view,
        note=f"emlddmm stack fit, atlas {stack.resolved}, {len(stack.sections)} sections",
    )
    return call


__all__ = ["stack_call"]
