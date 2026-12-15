"""SPOmiAlign as a script calls it: ``langslice.engines.spomialign``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.fits.inputs import NO_MASK, SCRIPT_MASK
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._shared import blocks
from langslice.engines._shared.candidates import for_section, section_mask, sections_of
from langslice.engines._shared.devices import AUTO
from langslice.engines._shared.inputs import inputs_block
from langslice.engines._shared.pixels import sample_pixels
from langslice.engines._spomialign import engine, matching
from langslice.engines._spomialign.canvas import Pair, pair_inputs
from langslice.library.proposal import Proposal
from langslice.library.proposals import Failed, Proposals
from langslice.library.section import FitFrame, Section
from langslice.runtime import executor

ENGINE_VERSION = "SPOmiAlign c7f8b7a"
MATCHER = "RoMa roma_outdoor, coarse resolution 560"
BRIGHTNESS = "8-bit, Nissl rendered dark on white"
FITS = ("transform", "warp")


@dataclass(frozen=True)
class _Ready:
    """Hold one section ready to match: the section, its fit frame (whose digest is
    its registration when the call began), the pair SPOmiAlign sees, the ``inputs``
    block of its record and the atlas image that was used."""

    section: Section
    frame: FitFrame
    pair: Pair
    inputs: dict[str, Any]
    resolved: str


def _run(mode: str, matches: int, device: str, pairs: list[Pair]) -> list[engine.EngineAnswer]:
    """Run the engine on every section's pair in the machine's engine service
    (:func:`langslice.runtime.executor.run`), or in this process without one: one
    matcher, kept loaded between calls."""
    absent = matching.weights_missing()
    try:
        return executor.run(
            engine.fit_pairs,
            [pair.engine_pair() for pair in pairs],
            mode=mode,
            top_k=matches,
            device_name=device,
            cost=executor.Cost(cpu=0),
        )
    except ENGINE_FAILURES as error:
        missing = [name for name in matching.weights_missing() if name in absent]
        if missing:
            raise RefusedError(
                RefusalCode.ENGINE_UNAVAILABLE,
                "SPOmiAlign's matcher weights are not in torch's "
                "hub cache and could not be downloaded: "
                + ", ".join(matching.WEIGHTS[name] for name in missing)
                + ". Use another method, or ask the user to install it.",
            ) from error
        first = str(error).strip().splitlines()[:1] or ["no message"]
        raise RefusedError(
            RefusalCode.FIT_FAILED, f"SPOmiAlign did not run: {type(error).__name__}: {first[0]}"
        ) from error


def _to_native(pair: Pair, canvas_xy: np.ndarray) -> np.ndarray:
    """Target-canvas points (2 x N) as native atlas px (2 x N)."""
    grid = (pair.from_canvas @ np.vstack([canvas_xy, np.ones(canvas_xy.shape[1])]))[:2]
    if pair.applied is None:
        return grid
    return sample_pixels(pair.applied, grid.T).T


def _full_map(frame: FitFrame, pair: Pair, matrix: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Native atlas px of every fit-grid pixel under SPOmiAlign's full map.

    A fit-grid pixel u sits at canvas px c = to_canvas u; SPOmiAlign takes c to
    M c + R(c) on the target canvas (R zero off the canvas, as ITK's field is), which
    :func:`_to_native` reads as native atlas px."""
    gh, gw = blocks.section_pixels(frame).shape[:2]
    ys, xs = np.mgrid[0:gh, 0:gw]
    u = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]).astype(np.float64)
    c = (pair.to_canvas @ u)[:2]
    linear = engine.homogeneous(matrix)
    moved = linear[:2, :2] @ c + linear[:2, 2:3]
    cx = c[0].reshape(gh, gw).astype(np.float32)
    cy = c[1].reshape(gh, gw).astype(np.float32)
    for axis in range(2):
        moved[axis] += cv2.remap(
            np.ascontiguousarray(residual[..., axis]),
            cx,
            cy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        ).ravel()
    return _to_native(pair, moved).T.reshape(gh, gw, 2)


def _refusal(section: Section, frame: FitFrame, mode: str) -> RefusedError | None:
    """Why the engine *mode* cannot start on this section, before the engine runs."""
    if frame.placed_atlas_to_section is None:
        return RefusedError(
            RefusalCode.PRECONDITION,
            "SPOmiAlign starts from the section's placement: give it a transform first",
        )
    if mode != engine.WARP and section.context().section(section.id).deformation:
        return RefusedError(
            RefusalCode.PRECONDITION,
            "this fit would write a new transform, which clears the "
            'section\'s deformation; fit "warp" to build on it',
        )
    return None


def _ready(
    section: Section,
    mode: str,
    mask: Any,
    *,
    section_image: str,
    atlas_image: str,
    smoothness_um: float,
    atlas_window: tuple[float, float],
) -> _Ready | RefusedError:
    """The section's pair, or why it cannot start."""
    frame = section.frame(atlas=(atlas_image, "annotation"), image=section_image)
    plane_image, resolved = blocks.atlas_plane(frame, atlas_image)
    refused = _refusal(section, frame, mode)
    if refused is not None:
        return refused
    label, weights = section_mask(mask, section)
    pair = pair_inputs(
        frame,
        plane_image,
        weights=weights,
        on_grid=mode == engine.WARP and frame.applied_map is not None,
        smoothness_um=smoothness_um,
        atlas_window=atlas_window,
    )
    reach = section.reach
    inputs = inputs_block(
        reach.run.workspace,
        reach.records.get(section.id),
        section_image=section_image,
        atlas_image=atlas_image,
        mask=label,
        damage=section.damaged_regions,
        resolved=resolved,
        brightness=BRIGHTNESS,
    )
    return _Ready(section, frame, pair, inputs.payload(), resolved)


@plain_numbers
def spomialign(
    sections: Any,
    *,
    fit: str = "transform",
    rigid: bool = False,
    mask: Any = None,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    smoothness_um: float = 150.0,
    matches: int = 5000,
    atlas_window: tuple[float, float] = (0.5, 99.5),
    device: str = AUTO,
) -> Proposals:
    """SPOmiAlign (feature matching with RoMa) on each section at its written
    placement, every section in one model load, as proposals not written:
    *fit* ``transform`` (an affine, or a rigid one with *rigid*) or ``warp``
    (a deformation on the section's linear placement, or on the deformation it
    holds). *mask* is a ``SectionMask`` or a fit-grid array (1 compared), or
    a dict of them by section id; matches outside it are dropped. *matches*
    is how many of the most confident matches are fitted; *smoothness_um*
    the warp's Gaussian sigma; *atlas_window* the percentiles of the atlas
    image inside the brain that map to black ink and to white; *device*
    ``auto`` (the first GPU when torch sees one, else the CPU), ``cpu``,
    ``cuda`` or a numbered GPU."""
    held = sections_of(sections)
    if fit not in FITS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}"
        )
    if rigid and fit != "transform":
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "rigid fits the transform alone: SPOmiAlign's warp "
            "follows an affine or the registration the section holds; give fit "
            '"transform" with rigid, or leave rigid false',
        )
    if int(matches) < engine.MIN_MATCHES:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"matches is at least {engine.MIN_MATCHES}")
    if not float(smoothness_um) > 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "smoothness_um is above 0")
    mode = engine.WARP if fit == "warp" else engine.RIGID if rigid else engine.AFFINE
    window = (float(atlas_window[0]), float(atlas_window[1]))
    ready: list[_Ready] = []
    failed: list[Failed] = []
    for section in held:
        got = _ready(
            section,
            mode,
            for_section(mask, section),
            section_image=section_image,
            atlas_image=atlas_image,
            smoothness_um=float(smoothness_um),
            atlas_window=window,
        )
        if isinstance(got, RefusedError):
            failed.append(Failed(section.id, None, None, got))
        else:
            ready.append(got)
    if not ready:
        return Proposals((), tuple(failed))
    settings = {
        "fit": fit,
        "rigid": bool(rigid),
        "section_image": section_image,
        "atlas_image": atlas_image,
        "mask": SCRIPT_MASK
        if any(each.inputs["mask"] == SCRIPT_MASK for each in ready)
        else NO_MASK,
        "smoothness_um": float(smoothness_um),
        "matches": int(matches),
        "atlas_window": list(window),
    }
    answers = _run(mode, int(matches), device, [each.pair for each in ready])
    made: list[Proposal] = []
    for each, got in zip(ready, answers, strict=True):
        if got.error or got.matrix is None or (mode == engine.WARP and got.residual is None):
            refusal = RefusedError(RefusalCode.FIT_FAILED, got.error or "no fit")
            failed.append(Failed(each.section.id, None, None, refusal))
            continue
        note = f"SPOmiAlign {mode}, atlas {each.resolved}, {got.pairs} pairs"
        if mode == engine.WARP:
            made.append(_warp_proposal(each, got, note, settings, matches=int(matches)))
        else:
            made.append(_transform_proposal(each, got.matrix, note, section_image))
    return Proposals(tuple(made), tuple(failed))


def _transform_proposal(ready: _Ready, matrix: np.ndarray, note: str, image: str) -> Proposal:
    """The section's transform SPOmiAlign fitted, as a proposal not written."""
    pair = ready.pair
    to_native = (pair.from_canvas @ engine.homogeneous(matrix) @ pair.to_canvas)[:2]
    return ready.section.transform_from(
        to_native, note=note, images=(image,), digest=ready.frame.digest
    )


def _warp_proposal(
    ready: _Ready,
    got: engine.EngineAnswer,
    note: str,
    settings: Mapping[str, Any],
    *,
    matches: int,
) -> Proposal:
    """The section's deformation SPOmiAlign fitted, as a proposal not written."""
    assert got.matrix is not None and got.residual is not None
    native = _full_map(ready.frame, ready.pair, got.matrix, got.residual)
    return ready.section.deformation_from(
        native,
        digest=ready.frame.digest,
        note=note,
        meta={"inputs": ready.inputs, "estimated": None},
        start="current" if ready.pair.on_grid else "linear",
        settings=settings,
        engine_settings={"matcher": MATCHER, "mode": engine.WARP, "matches": matches},
        engine_version=ENGINE_VERSION,
    )
