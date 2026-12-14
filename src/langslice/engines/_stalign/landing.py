"""Running STalign on the sections of one call and landing each result."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._shared import blocks
from langslice.engines._shared.pixels import placed_outline
from langslice.engines._stalign import engine
from langslice.engines._stalign.prepare import (
    LddmmCall,
    Prepared,
    grid_query,
    native_map,
    prepare_section,
    sorting_settings,
)
from langslice.engines._stalign.settings import (
    ENGINE_VERSION,
    FITS,
    RESOLUTIONS,
    Result,
)
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal


def run_engine(call: Callable[[], Result], folder: Path) -> Result:
    """Run an engine call in this process, its failures refused as ``FIT_FAILED``."""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        return call()
    except (*ENGINE_FAILURES, BrokenProcessPool) as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise RefusedError(RefusalCode.FIT_FAILED, f"STalign failed: {failure}") from exc


def fitted(call: LddmmCall, section: Prepared) -> engine.LddmmResult:
    """STalign's LDDMM of one prepared section, in this process."""
    request = engine.LddmmRequest(
        source=section.source.image,
        source_rows_um=section.source.rows_um,
        source_cols_um=section.source.cols_um,
        target=section.target.image,
        target_rows_um=section.target.rows_um,
        target_cols_um=section.target.cols_um,
        start=section.source.start,
        query_um=grid_query(section.target.size, section.target.um_per_px),
        settings=call.fit,
        machine=call.machine,
        points_source=None if section.points is None else section.points[0],
        points_target=None if section.points is None else section.points[1],
    )
    return run_engine(partial(engine.run_lddmm, request), call.folder / section.sid)


def sorted_weights(
    call: LddmmCall, section: Prepared, result: engine.LddmmResult
) -> np.ndarray | None:
    """The fit's P(match) on the section's fit grid, when it sorted the pixels."""
    if not call.sorts:
        return None
    return blocks.on_fit_grid(result.match_weights, section.target.size)


def chosen_settings(result: engine.LddmmResult) -> dict[str, Any]:
    """What the engine ran at, as the deformation records it."""
    return {
        "target_um": RESOLUTIONS.target_um,
        "atlas_um": RESOLUTIONS.source_um,
        **result.chosen,
        "device": result.device,
    }


def lddmm_call(
    ctx: ToolContext,
    machine: engine.Machine,
    *,
    section_image: str,
    extra_images: list[str],
    atlas_image: str,
    kernel_um: float,
    fit: str,
    displacement_um: float,
    sorting: dict[str, Any],
    iterations: int,
    view: bool,
    folder: Path,
    landmarks: bool = False,
    landmark_sd_um: float = 20.0,
) -> LddmmCall:
    """One STalign call's settings, checked; its files go in *folder*."""
    if fit not in FITS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}"
        )
    spreads, classes = sorting_settings(sorting)
    extra = blocks.extra_tuple(section_image, extra_images)
    settings = {
        "section_image": section_image,
        **({"extra_images": list(extra)} if extra else {}),
        "atlas_image": atlas_image,
        "mask": "none",
        "kernel_um": kernel_um,
        "fit": fit,
        "displacement_um": displacement_um,
        "sorting": sorting or {"method": "classic"},
        "iterations": iterations,
        "device": machine.device,
        **({"landmarks": True, "landmark_sd_um": landmark_sd_um} if landmarks else {}),
    }
    return LddmmCall(
        settings=settings,
        fit=engine.LddmmSettings(
            kernel_um=float(kernel_um),
            displacement_um=float(displacement_um),
            iterations=int(iterations),
            refit_transform=fit == "both",
            sorting=spreads,
            mixture_classes=classes,
            landmark_sd_um=float(landmark_sd_um),
        ),
        machine=machine,
        atlas_image=atlas_image,
        section_image=section_image,
        extra_images=extra,
        folder=folder,
        view=view,
        sorts=sorting.get("method", "classic") != "none",
        landmarks=bool(landmarks),
    )


def proposals(
    ctx: ToolContext,
    machine: engine.Machine,
    sections: list[str],
    **settings: Any,
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """STalign's LDDMM of *sections* as deformation proposals not written, one
    section after another, and each section that gave none with its refusal:
    what ``langslice.engines.stalign`` returns. With ``fit`` ``both`` the
    affine is refitted with the warp, and the whole map, affine and warp
    together, is the deformation proposed over the section's linear placement."""
    with TemporaryDirectory(prefix="langslice-stalign-") as scratch:
        call = lddmm_call(ctx, machine, view=False, folder=Path(scratch), **settings)
        return _proposed(ctx, call, sections)


def _proposed(
    ctx: ToolContext, call: LddmmCall, sections: list[str]
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    made: list[Proposal] = []
    failed: list[tuple[str, RefusedError]] = []
    for name in sections:
        prepared = prepare_section(ctx, call, name)
        if isinstance(prepared, dict):
            reason = RefusedError(
                RefusalCode.PRECONDITION,
                str(prepared.get("message", "")),
                cause=prepared.get("error"),
            )
            failed.append((name, reason))
            continue
        try:
            result = fitted(call, prepared)
        except RefusedError as refusal:
            failed.append((name, refusal))
            continue
        native = native_map(result.source_um, prepared.source, prepared.target)
        weights = sorted_weights(call, prepared, result)
        estimated = blocks.estimated_block(
            weights, placed_outline(prepared.frame, prepared.target.size)
        )
        made.append(
            ctx.section(prepared.sid).deformation_from(
                native,
                digest=prepared.frame.digest,
                note=f"STalign bend, atlas {prepared.resolved}",
                meta={"inputs": prepared.inputs, "estimated": estimated},
                weights=weights,
                start="current" if prepared.source.on_grid else "linear",
                settings=call.settings,
                engine_settings=chosen_settings(result),
                engine_version=ENGINE_VERSION,
            )
        )
    return made, failed
