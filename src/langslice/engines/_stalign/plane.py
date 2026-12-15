"""STalign's plane search as a script calls it: what ``langslice.engines.stalign_plane`` returns.

Each section's plane is searched alone, with STalign 2.0's own
``LDDMM_3D_to_slice`` pre-fit (a grid of starts, tilts of -6, 0 and 6 degrees
about either in-plane axis and shifts of -300, 0 and 300 um along the slicing
axis, then the best start refined, no warp), from the section's written
placement, against the atlas image read at 50 um. The search runs on the CPU in
STalign's worker processes; sections run side by side (:func:`langslice.runtime.executor.map`).
Its files go in a temporary folder deleted after.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._shared.pixels import placed_matrix
from langslice.engines._stalign import engine
from langslice.engines._stalign.landing import run_engine
from langslice.engines._stalign.prepare import section_frame, section_target
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal
from langslice.library.section import FitFrame
from langslice.runtime import executor


@dataclass(frozen=True)
class _PlaneCall:
    """Hold what every section of one plane search shares."""

    ctx: ToolContext
    machine: engine.Machine
    folder: Path
    section_image: str
    atlas_image: str


def target_to_atlas(frame: FitFrame, um: float) -> np.ndarray:
    """4 x 4: target (z, row um, col um) -> atlas um, through the section's
    linear placement and its plane (z along the unit normal)."""
    to_um = frame.plane.pixel_to_um()
    from_grid = np.linalg.inv(placed_matrix(frame))
    m = to_um @ from_grid
    d_row, d_col = m[:, 1] / um, m[:, 0] / um
    n = np.cross(d_col, d_row)
    n /= np.linalg.norm(n)
    basis = np.eye(4)
    basis[:3, 0], basis[:3, 1], basis[:3, 2], basis[:3, 3] = n, d_row, d_col, m[:, 2]
    return basis


def _search(call: _PlaneCall, name: str) -> Proposal | RefusedError:
    """Search one section's plane."""
    ctx = call.ctx
    try:
        sid = ctx.section(name).id
        frame, _plane_image, resolved = section_frame(
            ctx, sid, call.atlas_image, call.section_image
        )
        target = section_target(frame, ctx.section(sid), call.section_image, ())
        gw, gh = target.size
        um = target.um_per_px
        request = engine.PlaneRequest(
            atlas=ctx.atlas.name,
            atlas_image=resolved,
            target=target.image,
            target_rows_um=target.rows_um,
            target_cols_um=target.cols_um,
            start=np.linalg.inv(target_to_atlas(frame, um)),
            settings=engine.PlaneSettings(),
            machine=call.machine,
        )
        result = run_engine(partial(engine.run_plane_search, request), call.folder / sid)
        if not result.prefit.get("ran"):
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"STalign's plane search did not run on {sid} "
                f"({result.prefit.get('reason')}); the section keeps its placement.",
            )
        basis = np.linalg.inv(result.affine)
        middle = [(gh - 1) / 2 * um, (gw - 1) / 2 * um]
        centre = basis @ np.array([0.0, *middle, 1.0])
        normal = np.cross(basis[:3, 2], basis[:3, 1])
        plane = ctx.atlas.placement_of(normal.tolist(), centre[:3].tolist())
    except RefusedError as refusal:
        return refusal
    position = float(plane["position_mm"])
    angles = (float(plane["pitch_deg"]), float(plane["yaw_deg"]))
    return ctx.section(sid).placed_at(position).at(position_mm=position, angles=angles)


def plane_proposals(
    ctx: ToolContext,
    machine: engine.Machine,
    sections: list[str],
    section_image: str,
    atlas_image: str,
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """Each section's searched plane as a proposal not written, and each
    section the search failed on with its refusal."""
    if not sections:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "name at least one section")
    with TemporaryDirectory(prefix="langslice-stalign-plane-") as scratch:
        call = _PlaneCall(ctx, machine, Path(scratch), section_image, atlas_image)
        found = executor.map(
            partial(_search, call), sections, cost=executor.Cost(cpu=machine.threads)
        )
    made = [item for item in found if isinstance(item, Proposal)]
    failed = [
        (name, item)
        for name, item in zip(sections, found, strict=True)
        if isinstance(item, RefusedError)
    ]
    return made, failed


__all__ = ["plane_proposals", "target_to_atlas"]
