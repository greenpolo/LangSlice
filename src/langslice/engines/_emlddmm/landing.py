"""Landing the stack's fit: each section's result read as a proposal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._emlddmm import engine
from langslice.engines._emlddmm.run import (
    Lattice,
    expand,
    run_engine,
    share_set_aside,
    weights_on_grid,
)
from langslice.engines._emlddmm.settings import ENGINE_VERSION, Array, Options
from langslice.engines._emlddmm.stack import Placed, Stack
from langslice.engines._shared import blocks
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal


@dataclass(frozen=True)
class StackCall:
    """Hold what one ``langslice.engines.emlddmm`` call shares across its landing.

    Parameters
    ----------
    options
        The call's options, the device resolved.
    stack
        The stack.
    request
        The engine's request.
    lattices
        Where each section's map is read.
    settings
        The call's settings, as the reply and the deformation record them.
    asked
        What the call asked, for ``settings.json``.
    chosen
        What the call picked, for ``settings.json`` and the deformation record.
    routes
        How each section's result is written.
    digests
        Each section's registration digest when the call began.
    rigid, warp
        Whether the in-plane transform and the warp are fitted.
    view
        Whether pictures are sent.
    folder
        The call's folder in the job.
    note
        The words the registration's record carries.
    """

    options: Options
    stack: Stack
    request: engine.FitRequest
    lattices: list[Lattice]
    settings: dict[str, Any]
    asked: dict[str, Any]
    chosen: dict[str, Any]
    routes: dict[str, str]
    digests: dict[str, str]
    rigid: bool
    warp: bool
    view: bool
    folder: Path
    note: str

    @property
    def images(self) -> tuple[str, ...]:
        """Return the section images the fit read: its section image, then the further ones."""
        extra = self.settings.get("extra_images") or ()
        return (str(self.settings["section_image"]), *(str(name) for name in extra))


@dataclass(frozen=True)
class _Record:
    """Hold one section's result of the fit, read on its own plane.

    Parameters
    ----------
    placed
        The section on the stack.
    native
        The native atlas pixels at the lattice, ``(nh, nw, 2)``, with the warp if fitted.
    matrix
        The in-plane transform the fit implies, fit-grid pixels to native atlas pixels.
    weights
        The final sorting on the fit grid, or None without a warp.
    estimated
        The ``estimated`` block.
    off_plane_um
        The most the section's points lie off its own plane, um.
    moved_mm
        The median and the largest move inside the tissue, mm.
    set_aside
        The share of the tissue set aside as background and as artifact.
    """

    placed: Placed
    native: Array
    matrix: Array
    weights: np.ndarray | None
    estimated: dict[str, Any] | None
    off_plane_um: float
    moved_mm: tuple[float, float]
    set_aside: dict[str, float]

    @property
    def id(self) -> str:
        """Return the section's filename."""
        return self.placed.id


@dataclass(frozen=True)
class _StackLanding:
    """Read the stack's fit as one proposal per section."""

    call: StackCall

    def records(self, result: engine.FitResult) -> list[_Record]:
        """Read the fit on each section's own plane."""
        call = self.call
        records = []
        for i, (placed, lattice) in enumerate(zip(call.stack.sections, call.lattices, strict=True)):
            section = placed.section
            n_points = len(lattice.points)
            nat_full, off_plane = section.native_from_atlas(result.warped_um[i], lattice.shape)
            nat_lin, _ = section.native_from_atlas(result.linear_um[i], lattice.shape)
            gxy = np.concatenate([lattice.pixels.reshape(-1, 2), np.ones((n_points, 1))], 1)
            matrix = np.linalg.lstsq(gxy, nat_lin.reshape(-1, 2), rcond=None)[0].T
            w, h = section.size
            inside = section.outline[
                np.clip(lattice.pixels[..., 1].round().astype(int), 0, h - 1),
                np.clip(lattice.pixels[..., 0].round().astype(int), 0, w - 1),
            ]
            used = nat_full if call.warp else nat_lin
            moved = np.hypot(*(used - lattice.native).transpose(2, 0, 1)) * section.native_mm
            moved = moved[inside] if inside.any() else moved.ravel()
            weights = (
                weights_on_grid(call.stack, placed, result.match_weights[placed.slot])
                if call.warp
                else None
            )
            records.append(
                _Record(
                    placed=placed,
                    native=used,
                    matrix=matrix,
                    weights=weights,
                    estimated=blocks.estimated_block(weights, section.outline),
                    off_plane_um=float(np.abs(off_plane).max()),
                    moved_mm=(float(np.median(moved)), float(moved.max())),
                    set_aside=share_set_aside(result, placed),
                )
            )
        return records

    def proposal(self, lctx: ToolContext, record: _Record, *, from_current: bool) -> Proposal:
        """Propose the section's cut of the 3-D warp as its deformation.

        On top of what the section held when the call began (*from_current*)
        the proposal keeps that moment's digest; after the call's own
        transform it is the section as it now stands.
        """
        call = self.call
        section = record.placed.section
        sid = record.id
        current = from_current and section.applied is not None
        return lctx.section(sid).deformation_from(
            expand(record.native, *section.size),
            digest=call.digests[sid] if from_current else None,
            note=call.note,
            meta={
                "inputs": section.inputs,
                "estimated": record.estimated,
                "off_plane_um": {"max": round(record.off_plane_um, 1)},
            },
            weights=record.weights,
            settings=call.settings,
            engine_settings=call.chosen,
            engine_version=ENGINE_VERSION,
            start="current" if current else "linear",
        )


def stack_proposals(
    ctx: ToolContext, call: StackCall
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """The stack's fit as one proposal per section, not written, and each
    section that gave none with its refusal: what ``langslice.engines.emlddmm``
    returns. A section's slice motion alone (``fit`` ``transform``, on a section
    with no deformation) is its transform; otherwise its cut of the fit, the
    slice motion folded in, is its deformation on top of what it held. Run in
    this process."""
    landing = _StackLanding(call)
    result = run_engine(call.request, call.folder)
    made: list[Proposal] = []
    failed = list(call.stack.refused)
    for record in landing.records(result):
        route = call.routes[record.id]
        if route == "transform" and not call.warp:
            made.append(
                ctx.section(record.id).transform_from(
                    record.matrix,
                    note=call.note,
                    images=call.images,
                    digest=call.digests[record.id],
                )
            )
        elif route in ("transform", "deformation"):
            made.append(landing.proposal(ctx, record, from_current=True))
        else:
            refusal = RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"emlddmm proposes nothing for {record.id}: ask for its transform or a warp",
            )
            failed.append((record.id, refusal))
    return made, failed
