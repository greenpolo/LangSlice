"""emlddmm's plane fit as a script calls it: what ``langslice.engines.emlddmm_plane`` returns.

emlddmm's own joint fit of a serial-section stack (``slice_matching``: one 3-D
affine for the stack, a rigid motion per section) is run with the stack's
plane free (``lock_slice_axis`` off) and no warp, from the sections' written
placements. The 3-D affine it ends at is read as the stack's cutting angles
and each section's position on them; the sections' rigid in-plane motions are
not proposed. Its files go in a temporary folder deleted after.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._emlddmm import engine
from langslice.engines._emlddmm.run import (
    atlas_extent_um,
    build_request,
    chosen_settings,
    expand,
    lattice_of,
    run_engine,
    schedule_of,
)
from langslice.engines._emlddmm.settings import (
    ENGINE_VERSION,
    EXAMPLE,
    Options,
    check_iterations,
    check_sorting,
)
from langslice.engines._emlddmm.stack import Ask, Stack, build_stack
from langslice.engines._shared.sorting import Sorting
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal


@dataclass(frozen=True)
class FoundPlane:
    """Hold the plane emlddmm found for the stack.

    Parameters
    ----------
    pitch_deg, yaw_deg
        The stack's cutting angles.
    positions
        Each section's position on that plane, mm, in the stack's order.
    """

    pitch_deg: float
    yaw_deg: float
    positions: list[float]


def found_plane(ctx: ToolContext, stack: Stack, result: engine.FitResult) -> FoundPlane:
    """Read every section's plane from the fit's 3-D affine, at the slot it was fitted in."""
    atlas = ctx.atlas
    centre = np.asarray(result.centre_um, np.float64)
    inverse = np.linalg.inv(result.affine)
    found = [
        atlas.placement_of(
            result.affine[0, :3].tolist(),
            ((inverse @ np.array([z, 0.0, 0.0, 1.0]))[:3] + centre).tolist(),
        )
        for z in stack.slots * stack.spacing_um
    ]
    return FoundPlane(
        float(found[0]["pitch_deg"]),
        float(found[0]["yaw_deg"]),
        [float(plane["position_mm"]) for plane in found],
    )


def plane_proposals(
    ctx: ToolContext, ask: Ask, iterations: int
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """The stack's found plane as one position proposal per section, each held
    at it, and each section that could not enter the stack with its refusal."""
    steps = check_iterations(iterations)
    options = Options().resolved()
    stack = build_stack(ctx, options, ask)
    schedule = schedule_of(
        stack,
        steps,
        EXAMPLE.kernel_um,
        EXAMPLE.warp_freedom,
        rigid=True,
        warp=False,
        atlas_extent=atlas_extent_um(ctx),
    )
    request = build_request(
        options,
        ctx.atlas.name,
        stack,
        schedule,
        sorting=Sorting(),
        mode="plane",
        read_warp=False,
        points=tuple(np.zeros((0, 2)) for _ in stack.sections),
    )
    with tempfile.TemporaryDirectory(prefix="langslice-emlddmm-plane-") as folder:
        result = run_engine(request, Path(folder))
    plane = found_plane(ctx, stack, result)
    angles = (plane.pitch_deg, plane.yaw_deg)
    made = [
        ctx.section(placed.id).placed_at(position).at(position_mm=position, angles=angles)
        for placed, position in zip(stack.sections, plane.positions, strict=True)
    ]
    return made, list(stack.refused)


def free_plane_proposals(
    ctx: ToolContext,
    ask: Ask,
    *,
    kernel_um: float,
    warp_freedom: float,
    iterations: int,
    sorting: dict[str, Any],
    out_of_plane: bool,
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """emlddmm's whole slice-matching fit with the plane free: the stack's 3-D
    affine, each section's rigid motion and the 3-D warp together, from the
    sections' written placements. Each section's map is read on its plane at
    the stack's found angles (:func:`found_plane`) as a deformation held
    there, which moves the section to that plane's position when written; how
    far the map lies off that plane travels with it."""
    steps = check_iterations(iterations)
    sort = check_sorting(sorting)
    options = Options().resolved()
    stack = build_stack(ctx, options, ask)
    schedule = schedule_of(
        stack,
        steps,
        kernel_um,
        warp_freedom,
        rigid=True,
        warp=True,
        atlas_extent=atlas_extent_um(ctx),
    )
    lattices = [lattice_of(placed) for placed in stack.sections]
    request = build_request(
        options,
        ctx.atlas.name,
        stack,
        schedule,
        sorting=Sorting.from_given(sort),
        mode="plane",
        read_warp=True,
        points=tuple(lattice.points for lattice in lattices),
        out_of_plane=out_of_plane,
    )
    with tempfile.TemporaryDirectory(prefix="langslice-emlddmm-free-") as folder:
        result = run_engine(request, Path(folder))
    plane = found_plane(ctx, stack, result)
    angles = (plane.pitch_deg, plane.yaw_deg)
    settings = {
        "section_image": ask.section_image,
        **({"extra_images": list(ask.extra_images)} if ask.extra_images else {}),
        "atlas_image": ask.atlas_image,
        "kernel_um": kernel_um,
        "fit": "both",
        "plane": "free",
        "slot_um": ask.slot_um,
        "warp_freedom": warp_freedom,
        "iterations": int(iterations),
        "sorting": sort,
        **({"out_of_plane": True} if out_of_plane else {}),
    }
    chosen = chosen_settings(stack, options, schedule)
    made: list[Proposal] = []
    failed = list(stack.refused)
    for placed, lattice, position, warped in zip(
        stack.sections, lattices, plane.positions, result.warped_um, strict=True
    ):
        section = placed.section
        try:
            native, off = ctx.atlas.planes(
                position, pitch_deg=angles[0], yaw_deg=angles[1]
            ).onto_plane(np.asarray(warped, np.float64))
            made.append(
                ctx.section(placed.id).deformation_from(
                    expand(native.reshape(*lattice.shape, 2), *section.size),
                    position_mm=position,
                    angles=angles,
                    digest=section.digest,
                    note=f"emlddmm stack fit, plane free, atlas {stack.resolved}",
                    meta={
                        "inputs": section.inputs,
                        "off_plane_um": {"max": round(float(np.abs(off).max()), 1)},
                    },
                    settings=settings,
                    engine_settings=chosen,
                    engine_version=ENGINE_VERSION,
                )
            )
        except ValueError as exc:
            failed.append((placed.id, RefusedError(RefusalCode.FIT_FAILED, f"{placed.id}: {exc}")))
        except RefusedError as refusal:
            failed.append((placed.id, refusal))
    return made, failed


__all__ = ["FoundPlane", "found_plane", "free_plane_proposals", "plane_proposals"]
