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

import numpy as np

from langslice.engines._emlddmm import engine
from langslice.engines._emlddmm.run import (
    atlas_extent_um,
    build_request,
    run_engine,
    schedule_of,
)
from langslice.engines._emlddmm.settings import EXAMPLE, Options, check_iterations
from langslice.engines._emlddmm.stack import Ask, Stack, build_stack
from langslice.engines._shared.sorting import Sorting
from langslice.plugin_api import Proposal, Refused, ToolContext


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
    centre = (np.asarray(atlas.shape, float) - 1) / 2.0 * np.asarray(atlas.resolution_um)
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
) -> tuple[list[Proposal], list[tuple[str, Refused]]]:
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


__all__ = ["FoundPlane", "found_plane", "plane_proposals"]
