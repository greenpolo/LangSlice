"""Running STalign on the sections of one call and landing each result."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._lddmm.engine import LDDMMRegistration
from langslice.engines._shared import blocks
from langslice.engines._shared.pixels import placed_outline
from langslice.engines._shared.sorting import Sorting
from langslice.engines._stalign import engine
from langslice.engines._stalign.prepare import (
    LddmmCall,
    Prepared,
    grid_query,
    native_map,
    prepare_section,
    sorting_classes,
)
from langslice.engines._stalign.settings import (
    ENGINE_VERSION,
    FITS,
    RESOLUTIONS,
    SWAP,
    Result,
)
from langslice.engines._stalign.sorting import StalignSorting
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
    """The LDDMM of one prepared section: :func:`registered` (LangSlice's
    :class:`~langslice.engines._lddmm.engine.LDDMMRegistration`) where the
    transform is held and no landmark pulls, else STalign's own, in its
    worker."""
    if not call.fit.refit_transform and section.points is None:
        return run_engine(partial(registered, call, section), call.folder / section.sid)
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


def _image(values: np.ndarray, rows_um: np.ndarray, cols_um: np.ndarray) -> Image:
    """A ``(C, h, w)`` image on pixel centres *rows_um*, *cols_um* as an
    :class:`Image` in (x, y) micrometres."""
    affine = np.array(
        [
            [cols_um[1] - cols_um[0], 0.0, cols_um[0]],
            [0.0, rows_um[1] - rows_um[0], rows_um[0]],
            [0.0, 0.0, 1.0],
        ]
    )
    return Image(np.ascontiguousarray(np.moveaxis(values, 0, -1)), affine)


def registered(call: LddmmCall, section: Prepared) -> engine.LddmmResult:
    """STalign's 2-D LDDMM of one prepared section with the transform held,
    as :class:`~langslice.engines._lddmm.engine.LDDMMRegistration` fits it:
    the target image fixed, the atlas image moving, the start affine the
    initial transform, STalign's sorting as the mixture
    (:class:`~langslice.engines._stalign.sorting.StalignSorting`); the map
    read at every fit-grid pixel, as :func:`engine.fit_lddmm` reads it."""
    started = time.monotonic()
    settings, target, source = call.fit, section.target, section.source
    sorting = settings.sorting
    spreads = (
        1.0 if sorting.match_sd is None else sorting.match_sd,
        2.0 if sorting.background_sd is None else sorting.background_sd,
        5.0 if sorting.artifact_sd is None else sorting.artifact_sd,
    )
    classes = settings.mixture_classes
    mixture = (
        None
        if classes == "M"
        else StalignSorting(
            "classic" if classes is None else "em",
            target.image,
            spreads=spreads,
            artifact=classes == "MAB",
            background_mean=sorting.background_mean,
            artifact_mean=sorting.artifact_mean,
        )
    )
    method = LDDMMRegistration(
        kernel_um=settings.kernel_um,
        displacement_um=settings.displacement_um,
        time_steps=settings.time_steps,
        iterations=settings.iterations,
        matching_sd=spreads[0],
        mixture=mixture,
        starting_weight=1.0 if mixture is None else mixture.starting_weight,
        device=call.machine.device,
    )
    initial = AffineTransform(SWAP @ np.linalg.inv(source.start) @ SWAP)
    result = method.register(
        _image(target.image, target.rows_um, target.cols_um),
        _image(source.image, source.rows_um, source.cols_um),
        initial_transform=initial,
    )
    query = grid_query(target.size, target.um_per_px)
    mapped = result.transform.transform_points(query[:, ::-1])[:, ::-1]
    shape = target.image.shape[1:]
    matching = np.ones(shape) if mixture is None else mixture.weights[0]
    record = dict(result.parameters["LDDMMRegistration"])
    return engine.LddmmResult(
        source_um=mapped,
        affine=source.start,
        match_weights=matching,
        background_weights=np.zeros(shape) if mixture is None else mixture.weights[2],
        artifact_weights=np.zeros(shape) if mixture is None else mixture.weights[1],
        energy=np.zeros((0, 3)),
        chosen={
            "niter": settings.iterations,
            "sigmaR": record["regularizer_sd"],
            "epV": record["learning_rate"],
            "method": "LDDMMRegistration",
        },
        device=str(record["device"]),
        seconds=time.monotonic() - started,
        gpu_wait_s=float(record["gpu_wait_s"]),
    )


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
    sorting: str,
    artifact: bool,
    spreads: Sorting,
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
    classes = sorting_classes(sorting, artifact)
    extra = blocks.extra_tuple(section_image, extra_images)
    settings = {
        "section_image": section_image,
        **({"extra_images": list(extra)} if extra else {}),
        "atlas_image": atlas_image,
        "mask": "none",
        "kernel_um": kernel_um,
        "fit": fit,
        "displacement_um": displacement_um,
        "sorting": {
            "method": sorting,
            **spreads.given(),
            **({"artifact": True} if artifact else {}),
        },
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
        sorts=sorting != "none",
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
