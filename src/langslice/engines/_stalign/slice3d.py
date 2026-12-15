"""STalign's 3-D-to-slice fit as a script calls it: what ``langslice.engines.stalign_3d`` returns.

Each section is fitted alone as STalign 2.0's ``LDDMM_3D_to_slice`` fits it
(Clifton et al. 2023), with LangSlice's
:class:`~langslice.engines._lddmm.engine.LDDMMRegistration`: from the
section's written placement, the 3-D affine and the 3-D warp together,
against the atlas image read at 50 um (the plane search is
``stalign_plane``, a call of its own). The warp may carry the section off
any one plane; LangSlice keeps a section on one plane cut at the stack's
cutting angles, so the fitted map is read back on the plane at the stack's
angles through the tissue's fitted centre: that plane's position, and each
fit-grid pixel's point projected onto it along its normal (the in-plane
deformation). How far the tissue lies off that plane, and the angles of the
plane that fits the tissue best, travel with each proposal. Sections run
one after another, on the GPU when there is one.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._lddmm.engine import LDDMMRegistration
from langslice.engines._shared.atlas_average import averaged_image
from langslice.engines._shared.pixels import placed_matrix, placed_outline
from langslice.engines._stalign import engine
from langslice.engines._stalign.landing import run_engine
from langslice.engines._stalign.prepare import (
    _Target,
    grid_query,
    section_frame,
    section_target,
)
from langslice.engines._stalign.settings import ENGINE_VERSION
from langslice.engines._stalign.sorting import StalignSorting
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal
from langslice.library.section import FitFrame


@dataclass(frozen=True)
class SliceSettings:
    """STalign's settings of its 3-D-to-slice fit as ``stalign_3d`` runs it:
    the three pixel classes' spreads (``sigmaM``, ``sigmaB``, ``sigmaA``),
    the artifact and background brightnesses (``muA``, ``muB``), the time
    steps and how far the velocity grid reaches past the atlas (``expand``)."""

    spread: float = 2.0
    artifact_mean: float = 3.0
    background_mean: float = 0.0
    time_steps: int = 4
    expand: float = 1.25


SLICE = SliceSettings()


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


def volume_image(atlas: str, image: str) -> Image:
    """The atlas image at 50 um as STalign's 3-D fit reads it: over its mean
    absolute value, then its squared deviation as a second channel, on the
    atlas's micrometres."""
    averaged = averaged_image(atlas, image)
    values = averaged.image / np.mean(np.abs(averaged.image))
    stacked = np.stack([values, (values - values.mean()) ** 2], -1)
    affine = np.zeros((4, 4))
    for axis in range(3):
        held = averaged.axes[axis]
        affine[axis, 2 - axis] = held[1] - held[0]
        affine[axis, 3] = held[0]
    affine[3, 3] = 1.0
    return Image(stacked, affine)


def fitted_points(
    call: _SliceCall, target: _Target, start: np.ndarray, atlas: Image
) -> tuple[np.ndarray, dict[str, Any], str]:
    """Every fit-grid pixel's atlas point (atlas um) under the 3-D-to-slice
    fit from *start* (target (z, row um, col um) to atlas um), the fit's
    record and its device."""
    rows, cols = target.rows_um, target.cols_um
    fixed = Image(
        np.ascontiguousarray(np.moveaxis(target.image, 0, -1)),
        np.array(
            [[cols[1] - cols[0], 0.0, cols[0]], [0.0, rows[1] - rows[0], rows[0]], [0, 0, 1.0]]
        ),
    )
    embedding = AffineTransform(start[:, [2, 1, 3]])
    sorting = StalignSorting(
        "classic",
        target.image,
        spreads=(SLICE.spread, SLICE.spread, SLICE.spread),
        background_mean=SLICE.background_mean,
        artifact_mean=SLICE.artifact_mean,
    )
    method = LDDMMRegistration(
        kernel_um=call.kernel_um,
        displacement_um=call.displacement_um,
        time_steps=SLICE.time_steps,
        iterations=call.iterations,
        matching_sd=SLICE.spread,
        expand=SLICE.expand,
        mixture=sorting,
        starting_weight=sorting.starting_weight,
        refit_affine=True,
        affine_step_control=True,
        device=call.machine.device,
    )
    result = method.register(fixed, atlas, initial_transform=embedding)
    query = grid_query(target.size, target.um_per_px)
    record = dict(result.parameters["LDDMMRegistration"])
    return result.transform.transform_points(query[:, ::-1]), record, str(record["device"])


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
        found, record, device = run_engine(
            partial(
                fitted_points,
                call,
                target,
                target_to_atlas(frame, um),
                volume_image(ctx.atlas.name, resolved),
            ),
            call.folder / sid,
        )
        points = found.reshape(gh, gw, 3)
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
            },
            settings=call.settings,
            engine_settings={
                "sigmaR": record["regularizer_sd"],
                "epV": record["learning_rate"],
                "epL": record["affine_learning_rate"][0],
                "epT": record["affine_learning_rate"][1],
                "niter": record["iterations"],
                "method": "LDDMMRegistration",
                "device": device,
            },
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
