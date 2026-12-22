"""SPOmiAlign as a script calls it: ``langslice.engines.spomialign``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import blocks
from langslice.engines.candidates import (
    NO_MASK,
    SCRIPT_MASK,
    candidate_planes,
    fit_each,
    for_section,
    section_mask,
    sections_of,
)
from langslice.engines.devices import AUTO, fits_on_gpu
from langslice.engines.pixels import sample_pixels
from langslice.engines.spomialign_fit import engine, matching
from langslice.engines.spomialign_fit.canvas import Pair, pair_inputs
from langslice.job.proposal import Proposal, digest_now
from langslice.job.proposals import Failed, Proposals
from langslice.job.section import Section
from langslice.runtime import executor

ENGINE_VERSION = "SPOmiAlign c7f8b7a"
MATCHER = "RoMa roma_outdoor, coarse resolution 560"
BRIGHTNESS = "8-bit, Nissl rendered dark on white"
FITS = ("transform", "warp")
STARTS = ("current", "linear")


@dataclass(frozen=True)
class _Ready:
    """One section ready to match: it, its digest as read, the pair SPOmiAlign sees, its ``inputs``
    block and the atlas image used.
    """

    section: Section
    digest: str
    pair: Pair
    inputs: dict[str, Any]
    resolved: str


SECTIONS_AT_ONCE = 4
"""Sections of a call worked on together on a GPU: one is matched while the others' canvases,
fills and records are made on the CPU, which takes about twice as long as the matching. Without a
GPU the matching is nearly all of a section's time and one section is worked on at a time."""


def _run(mode: str, matches: int, device: str, pair: Pair) -> engine.EngineAnswer:
    """Run the engine on one section's pair in the engine service, or here without one."""
    try:
        return executor.run(
            engine.fit_pair,
            pair.engine_pair(),
            mode=mode,
            top_k=matches,
            device_name=device,
            cost=executor.Cost(cpu=0),
        )
    except ENGINE_FAILURES as error:
        raise _did_not_run(error) from error


def _load(device: str) -> None:
    """Load the matcher where :func:`_run` will use it; ``ENGINE_UNAVAILABLE`` when its weights
    are missing and cannot be downloaded, ``FIT_FAILED`` for any other failure."""
    absent = matching.weights_missing()
    try:
        executor.run(engine.load, device, cost=executor.Cost(cpu=0))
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
        raise _did_not_run(error) from error


def _did_not_run(error: BaseException) -> RefusedError:
    """The refusal of a run that ended in *error*."""
    first = str(error).strip().splitlines()[:1] or ["no message"]
    return RefusedError(
        RefusalCode.FIT_FAILED, f"SPOmiAlign did not run: {type(error).__name__}: {first[0]}"
    )


def _to_native(pair: Pair, canvas_xy: np.ndarray) -> np.ndarray:
    """Target-canvas points (2 x N) as native atlas px (2 x N)."""
    grid = (pair.from_canvas @ np.vstack([canvas_xy, np.ones(canvas_xy.shape[1])]))[:2]
    if pair.applied is None:
        return grid
    return sample_pixels(pair.applied, grid.T).T


def _full_map(section: Section, pair: Pair, matrix: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Native atlas px of every fixed image grid pixel under SPOmiAlign's full map."""
    gw, gh = section.fixed_size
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


def _refusal(section: Section, mode: str) -> RefusedError | None:
    """Why the engine *mode* cannot start on this section, before the engine runs."""
    if section.affine is None:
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
    max_match_shift_um: float | None,
    initial_transform: str,
) -> _Ready:
    """The section's pair."""
    digest = digest_now(section.reach, section.reach.records.get(section.id))
    plane_image = blocks.moving_image(section, atlas_image).array
    resolved = blocks.resolved_name(section, atlas_image)
    stain = blocks.section_rgb(section, section_image)
    label, weights = section_mask(mask, section)
    labels = np.asarray(blocks.moving_image(section, "annotation").array)
    applied = None
    if mode == engine.WARP and initial_transform == "current":
        applied = blocks.applied_map(section)
    pair = pair_inputs(
        section,
        stain,
        plane_image,
        labels,
        weights=weights,
        applied=None if applied is None else np.asarray(applied, np.float32),
        smoothness_um=smoothness_um,
        atlas_window=atlas_window,
        max_match_shift_um=max_match_shift_um,
    )
    inputs = blocks.inputs_block(
        section,
        section_image=section_image,
        atlas_image=atlas_image,
        mask=label,
        brightness=BRIGHTNESS,
    )
    return _Ready(section, digest, pair, inputs, resolved)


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
    max_match_shift_um: float | None = None,
    initial_transform: str = "current",
    atlas_window: tuple[float, float] = (0.5, 99.5),
    device: str = AUTO,
) -> Proposals:
    """SPOmiAlign (feature matching with RoMa) on each section at its written placement, in one
    model load, as proposals not written.

    - *fit*: ``transform`` (an affine, or rigid with *rigid*) or ``warp`` (a deformation, on what
      *initial_transform* names).
    - *mask*: a ``SectionMask``, a fixed image grid array or a dict of them by section id; matches
      outside it are dropped.
    - *matches*: how many of the most confident matches are fitted.
    - *max_match_shift_um*: matches that move tissue further than this from where the fit starts
      are dropped (None keeps all). SPOmiAlign rejects no outliers of its own, and one confident
      false match across the section throws the warp there by millimetres; give the largest
      error the start can have.
    - *initial_transform*: the warp starts on ``"current"`` (the section's registration, its
      deformation included; the warp is added to it) or ``"linear"`` (its linear placement alone;
      the warp replaces the deformation it holds, the way to fit a bad warp again). A transform
      written again unchanged keeps the deformation.
    - *smoothness_um*: the warp's Gaussian sigma.
    - *atlas_window*: the percentiles of the atlas image inside the brain that map to black and
      to white.
    - *device*: ``auto`` (the first GPU torch sees, else the CPU), ``cpu``, ``cuda`` or a numbered
      GPU.
    """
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
    if initial_transform not in STARTS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"initial_transform is one of {', '.join(STARTS)}; got {initial_transform!r}",
        )
    if max_match_shift_um is not None and not float(max_match_shift_um) > 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "max_match_shift_um is above 0, or None")
    if int(matches) < engine.MIN_MATCHES:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"matches is at least {engine.MIN_MATCHES}")
    if not float(smoothness_um) > 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "smoothness_um is above 0")
    mode = engine.WARP if fit == "warp" else engine.RIGID if rigid else engine.AFFINE
    window = (float(atlas_window[0]), float(atlas_window[1]))
    shift_um = None if max_match_shift_um is None else float(max_match_shift_um)
    masks = {section.id: for_section(mask, section) for section in held}
    refused: list[Failed] = []
    able: list[Section] = []
    for section in held:
        refusal = _refusal(section, mode)
        if refusal is not None:
            refused.append(Failed(section.id, None, None, refusal))
            continue
        blocks.resolved_name(section, atlas_image)
        blocks.image_reference(section, section_image)
        section_mask(masks[section.id], section)
        able.append(section)
    if not able:
        return Proposals((), tuple(refused))
    settings = {
        "fit": fit,
        "rigid": bool(rigid),
        "section_image": section_image,
        "atlas_image": atlas_image,
        "mask": NO_MASK if all(masks[section.id] is None for section in able) else SCRIPT_MASK,
        "smoothness_um": float(smoothness_um),
        "matches": int(matches),
        "max_match_shift_um": shift_um,
        "initial_transform": initial_transform,
        "atlas_window": list(window),
    }

    def fitted(section: Section, _position_mm: float | None, _angles: Any) -> Proposal:
        ready = _ready(
            section,
            mode,
            masks[section.id],
            section_image=section_image,
            atlas_image=atlas_image,
            smoothness_um=float(smoothness_um),
            atlas_window=window,
            max_match_shift_um=shift_um,
            initial_transform=initial_transform,
        )
        got = _run(mode, int(matches), device, ready.pair)
        if got.error or got.matrix is None or (mode == engine.WARP and got.residual is None):
            raise RefusedError(RefusalCode.FIT_FAILED, got.error or "no fit")
        note = f"SPOmiAlign {mode}, atlas {ready.resolved}, {got.pairs} pairs"
        if mode == engine.WARP:
            return _warp_proposal(ready, got, note, settings, matches=int(matches))
        return _transform_proposal(ready, got.matrix, note, section_image)

    _load(device)
    at_once = SECTIONS_AT_ONCE if fits_on_gpu(device) else 1
    made = fit_each(able, candidate_planes(None), fitted, at_once=at_once, engine="spomialign")
    return Proposals(made.items, (*refused, *made.failed))


def _transform_proposal(ready: _Ready, matrix: np.ndarray, note: str, image: str) -> Proposal:
    """The section's transform SPOmiAlign fitted, as a proposal not written."""
    pair = ready.pair
    to_native = (pair.from_canvas @ engine.homogeneous(matrix) @ pair.to_canvas)[:2]
    return ready.section.transform_from(to_native, note=note, images=(image,), digest=ready.digest)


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
    native = _full_map(ready.section, ready.pair, got.matrix, got.residual)
    return ready.section.deformation_from(
        native,
        digest=ready.digest,
        note=note,
        meta={"inputs": ready.inputs, "estimated": None},
        initial_transform="current" if ready.pair.on_grid else "linear",
        settings=settings,
        engine_settings={"matcher": MATCHER, "mode": engine.WARP, "matches": matches},
        engine_version=ENGINE_VERSION,
    )
