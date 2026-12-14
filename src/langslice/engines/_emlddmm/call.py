"""One emlddmm stack fit, checked and built: what ``langslice.engines.emlddmm`` runs.

emlddmm (Apache-2.0, vendored as ``langslice._vendor.emlddmm``) runs in
LangSlice's process: ``engine.py`` imports it when a call runs. The fit is
emlddmm's joint fit of the placed sections against the 3-D atlas on the
stack's current plane (``lock_slice_axis``): one 3-D warp read in each
section's own plane, proposed per section. The warp moves points within the
planes (``out_of_plane=False``), or with ``out_of_plane`` along the slicing
axis too, emlddmm's default; each section then keeps the part in its plane.

Frames. The stack frame has z along the planes' normal and (row, column) along the displayed
atlas rows and columns, origin at the most anterior section's plane centre. Section k sits at its
distance from that plane, snapped to a slot grid ``slot_um`` apart along the slicing axis (the
agent's choice, no default; emlddmm needs evenly spaced slices, an empty slot carries no data,
``W0`` 0). Each section enters already placed: its section image (by name), grey, read as it is in
[0, 1], area-averaged to ``section_um``, resampled through the
section's current registration (its
deformation included, ``FitFrame.applied_map``) onto the stack's in-plane grid, which is the union
of the sections' footprints. Marked damage (with the native margin) and everything outside the
image get weight 0. The background mean muB is 1 on a white slide (the median of the image
border over 0.5: brightfield, with muA 0) or 0 on a black one (fluorescence). The atlas
image is read from BrainGlobe at 50 um
(``_atlas_average.py``), divided by its mean.

Files go in the call's folder (a temporary one, deleted after the call):
``settings.json`` (asked, chosen, options, what emlddmm chose, whether its
energy record was captured), ``sections.csv`` (the stack's per-section
results), ``A.json`` (emlddmm's own matrices), ``energy.csv`` and
``energy.png``, ``images/``, ``weights.npz`` and ``log.txt`` (what emlddmm
printed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langslice.engines._emlddmm.landing import StackCall
from langslice.engines._emlddmm.run import (
    atlas_extent_um,
    build_request,
    chosen_settings,
    lattice_of,
    route_of,
    schedule_of,
)
from langslice.engines._emlddmm.settings import (
    FITS,
    Options,
    check_iterations,
    check_sorting,
)
from langslice.engines._emlddmm.stack import Ask, build_stack
from langslice.engines._shared.sorting import Sorting
from langslice.plugin_api import (
    RefusalCode,
    RefusedError,
    ToolContext,
)


def stack_call(
    ctx: ToolContext,
    options: Options,
    ask: Ask,
    kernel_um: float,
    fit: str,
    warp_freedom: float,
    iterations: int,
    sorting: dict[str, Any],
    view: bool,
    folder: Path,
    out_of_plane: bool = False,
) -> StackCall:
    """One stack fit, checked and built: the stack, the engine's request and
    how each section's result lands; its files go in *folder*."""
    if fit not in FITS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}"
        )
    rigid, warp = fit in ("transform", "both"), fit in ("warp", "both")
    steps = check_iterations(iterations)
    sort = check_sorting(sorting)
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
        ctx.atlas.name,
        stack,
        schedule,
        sorting=Sorting.from_given(sort),
        mode="stack",
        read_warp=warp,
        points=tuple(lattice.points for lattice in lattices),
        out_of_plane=out_of_plane,
    )
    settings = {
        "section_image": ask.section_image,
        **({"extra_images": list(ask.extra_images)} if ask.extra_images else {}),
        "atlas_image": ask.atlas_image,
        "mask": ask.mask,
        "kernel_um": kernel_um,
        "fit": fit,
        "slot_um": ask.slot_um,
        "warp_freedom": warp_freedom,
        "iterations": int(iterations),
        "sorting": sort,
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
        folder=folder,
        note=f"emlddmm stack fit, atlas {stack.resolved}, {len(stack.sections)} sections",
    )
    return call


__all__ = ["stack_call"]
