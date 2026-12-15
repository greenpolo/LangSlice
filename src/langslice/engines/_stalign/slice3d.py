"""STalign's 3-D-to-slice fit as a script calls it: what ``langslice.engines.stalign_3d`` returns.

Each section is fitted alone with STalign 2.0's ``LDDMM_3D_to_slice`` as
published: from the section's written placement, its pre-fit of the plane,
then the 3-D affine and the 3-D warp together, against the atlas image read at
50 um. The warp may carry the section off any one plane; LangSlice keeps a
section on one plane cut at the stack's cutting angles, so the fitted map is
read back on the plane at the stack's angles through the tissue's fitted
centre: that plane's position, and each fit-grid pixel's point projected onto
it along its normal (the in-plane deformation). How far the tissue lies off
that plane, and the angles of the plane that fits the tissue best, travel with
each proposal. Sections run one after another, on the GPU when there is one.
Its files go in a temporary folder deleted after.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._shared.pixels import placed_outline
from langslice.engines._stalign import engine
from langslice.engines._stalign.landing import run_engine
from langslice.engines._stalign.plane import target_to_atlas
from langslice.engines._stalign.prepare import grid_query, section_frame, section_target
from langslice.engines._stalign.settings import ENGINE_VERSION
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal


@dataclass(frozen=True)
class _SliceCall:
    """Hold what every section of one 3-D-to-slice call shares."""

    ctx: ToolContext
    machine: engine.Machine
    folder: Path
    section_image: str
    atlas_image: str
    kernel_um: float
    displacement_um: float
    iterations: int

    @property
    def settings(self) -> dict[str, Any]:
        """The call's settings, as the deformation records them."""
        return {
            "section_image": self.section_image,
            "atlas_image": self.atlas_image,
            "kernel_um": self.kernel_um,
            "displacement_um": self.displacement_um,
            "iterations": self.iterations,
            "fit": "3d_to_slice",
            "device": self.machine.device,
        }


def _own_angles(ctx: ToolContext, points: np.ndarray, centre: np.ndarray) -> list[float] | None:
    """The cutting angles of the plane that fits *points* best; None past the tilt limit."""
    _values, vectors = np.linalg.eigh(np.cov((points - centre).T))
    try:
        own = ctx.atlas.placement_of(vectors[:, 0].tolist(), centre.tolist())
    except RefusedError:
        return None
    return [round(float(own["pitch_deg"]), 3), round(float(own["yaw_deg"]), 3)]


def _fit(call: _SliceCall, name: str) -> Proposal | RefusedError:
    """Fit one section and read its map on the plane at the stack's angles."""
    ctx = call.ctx
    try:
        section = ctx.section(name)
        sid = section.id
        frame, _plane_image, resolved = section_frame(
            ctx, sid, call.atlas_image, call.section_image
        )
        if frame.placed_atlas_to_section is None:
            raise RefusedError(RefusalCode.PRECONDITION, f"{sid} needs a transform first")
        target = section_target(frame, ctx.section(sid), call.section_image, ())
        gw, gh = target.size
        um = target.um_per_px
        request = engine.SliceRequest(
            plane=engine.PlaneRequest(
                atlas=ctx.atlas.name,
                atlas_image=resolved,
                target=target.image,
                target_rows_um=target.rows_um,
                target_cols_um=target.cols_um,
                start=np.linalg.inv(target_to_atlas(frame, um)),
                settings=engine.PlaneSettings(),
                machine=call.machine,
            ),
            kernel_um=call.kernel_um,
            displacement_um=call.displacement_um,
            iterations=call.iterations,
            query_um=grid_query(target.size, um),
        )
        result = run_engine(partial(engine.run_slice_fit, request), call.folder / sid)
        points = result.source_um.reshape(gh, gw, 3)
        tissue = placed_outline(frame, (gw, gh))
        inside = points[tissue] if tissue.any() else points.reshape(-1, 3)
        centre = inside.mean(axis=0)
        pitch, yaw = (float(value) for value in section.angles)
        to_um = frame.plane.pixel_to_um().reshape(-1, 3, 3)[0]
        stack_normal = np.cross(to_um[:, 0], to_um[:, 1])
        placed = ctx.atlas.placement_of(stack_normal.tolist(), centre.tolist())
        position = float(placed["position_mm"])
        try:
            native, off = ctx.atlas.planes(position, pitch_deg=pitch, yaw_deg=yaw).onto_plane(
                points
            )
        except ValueError as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"STalign carried {sid} to a plane outside the atlas ({exc}); "
                "the section keeps its placement.",
            ) from exc
        off_inside = np.abs(off[tissue] if tissue.any() else off)
        return section.deformation_from(
            native,
            position_mm=position,
            angles=(pitch, yaw),
            digest=frame.digest,
            note=f"STalign 3-D to slice, atlas {resolved}",
            meta={
                "off_plane_um": {
                    "median": round(float(np.median(off_inside)), 1),
                    "max": round(float(off_inside.max()), 1),
                },
                "own_angles": _own_angles(ctx, inside, centre),
                "prefit": {"ran": bool(result.prefit.get("ran"))},
            },
            settings=call.settings,
            engine_settings={**result.chosen, "device": result.device},
            engine_version=ENGINE_VERSION,
        )
    except RefusedError as refusal:
        return refusal


def slice_proposals(
    ctx: ToolContext,
    machine: engine.Machine,
    sections: list[str],
    *,
    section_image: str,
    atlas_image: str,
    kernel_um: float,
    displacement_um: float,
    iterations: int,
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """Each section's 3-D-to-slice fit as a deformation proposal held at its
    plane, not written, and each section that gave none with its refusal."""
    if not sections:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "name at least one section")
    if int(iterations) < 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"iterations is 0 or more; got {iterations}")
    made: list[Proposal] = []
    failed: list[tuple[str, RefusedError]] = []
    with TemporaryDirectory(prefix="langslice-stalign-3d-") as scratch:
        call = _SliceCall(
            ctx,
            machine,
            Path(scratch),
            section_image,
            atlas_image,
            float(kernel_um),
            float(displacement_um),
            int(iterations),
        )
        for name in sections:
            found = _fit(call, name)
            if isinstance(found, RefusedError):
                failed.append((name, found))
            else:
                made.append(found)
    return made, failed


__all__ = ["slice_proposals"]
