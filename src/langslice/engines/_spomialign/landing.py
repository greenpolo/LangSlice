"""Running SPOmiAlign on the sections of a call and landing each result."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.engines._shared import blocks
from langslice.engines._shared.pixels import sample_pixels
from langslice.engines._spomialign import engine, matching
from langslice.engines._spomialign.canvas import Pair, pair_inputs
from langslice.engines._spomialign.settings import (
    BRIGHTNESS,
    ENGINE_VERSION,
    FITS,
    MATCHER,
    MIN_MATCHES,
    WRITES,
    Options,
    mode_of,
)
from langslice.plugin_api import (
    FitFrame,
    Proposal,
    RefusalCode,
    Refused,
    Section,
    ToolContext,
)
from langslice.runtime import service


def _engine(options: Options, mode: str, matches: int, pairs: list[Pair]) -> engine.EngineRun:
    """Run the engine on every section's pair in the machine's engine service
    (:mod:`langslice.runtime.service`), or in this process without one: one
    matcher, kept loaded between calls."""
    absent = matching.weights_missing()
    try:
        return service.run(
            engine.fit_pairs,
            [pair.engine_pair() for pair in pairs],
            mode=mode,
            top_k=matches,
            device_name=options.device,
        )
    except ENGINE_FAILURES as error:
        missing = [name for name in matching.weights_missing() if name in absent]
        if missing:
            raise Refused(
                RefusalCode.ENGINE_UNAVAILABLE,
                "SPOmiAlign's matcher weights are not in torch's "
                "hub cache and could not be downloaded: "
                + ", ".join(matching.WEIGHTS[name] for name in missing)
                + ". Use another method, or ask the user to install it.",
            ) from error
        first = str(error).strip().splitlines()[:1] or ["no message"]
        raise Refused(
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


def _refusal(view_of: Section, frame: FitFrame, mode: str) -> Refused | None:
    """Why the engine *mode* cannot start on this section, before the engine runs."""
    frozen = [prop for prop in WRITES[mode] if prop in view_of.frozen]
    if frozen:
        return Refused(
            RefusalCode.FROZEN, f"the section's {' and '.join(frozen)} may not be changed"
        )
    if frame.placed_atlas_to_section is None:
        return Refused(
            RefusalCode.PRECONDITION,
            "SPOmiAlign starts from the section's placement: give it a transform first",
        )
    if mode != engine.WARP and view_of.deformation:
        return Refused(
            RefusalCode.PRECONDITION,
            "this fit would write a new transform, which clears the "
            'section\'s deformation; fit "warp" to build on it',
        )
    return None


@dataclass(frozen=True)
class _Call:
    """Hold what every section of one ``spomialign`` call shares.

    Parameters
    ----------
    mode
        The engine's mode (``rigid``, ``affine``, ``warp`` or ``affine_warp``).
    section_image, atlas_image, mask
        The images and mask asked for.
    smoothness_um
        The warp's smoothing, um.
    matches
        How many of the most confident pairs are used.
    view
        Whether pictures are sent.
    options
        The call's options.
    settings
        The call's settings, as the reply and the deformation record them.
    """

    mode: str
    section_image: str
    atlas_image: str
    mask: str
    smoothness_um: float
    matches: int
    view: bool
    options: Options
    settings: dict[str, Any]


@dataclass(frozen=True)
class _Ready:
    """Hold one section ready to match.

    Parameters
    ----------
    sid
        The section's filename.
    frame
        Its fit frame, whose digest is its registration when the call began.
    pair
        The pair SPOmiAlign sees.
    inputs
        The ``inputs`` block of its reply.
    resolved
        The atlas image that was used.
    """

    sid: str
    frame: FitFrame
    pair: Pair
    inputs: dict[str, Any]
    resolved: str


def _call(
    options: Options,
    fit: str,
    rigid: bool,
    section_image: str,
    atlas_image: str,
    mask: str,
    smoothness_um: float,
    matches: int,
    view: bool,
    sections: list[str],
) -> _Call:
    """Check a call's arguments and gather them."""
    if fit not in FITS:
        raise Refused(RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}")
    if rigid and fit != "transform":
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            "rigid fits the transform alone: SPOmiAlign's warp "
            "follows an affine or the registration the section holds; give fit "
            '"transform" with rigid, or leave rigid false',
        )
    if not sections:
        raise Refused(RefusalCode.BAD_ARGUMENT, "name one to twenty sections")
    if int(matches) < MIN_MATCHES:
        raise Refused(RefusalCode.BAD_ARGUMENT, f"matches is at least {MIN_MATCHES}")
    if not float(smoothness_um) > 0:
        raise Refused(RefusalCode.BAD_ARGUMENT, "smoothness_um is above 0")
    settings = {
        "fit": fit,
        "rigid": bool(rigid),
        "section_image": section_image,
        "atlas_image": atlas_image,
        "mask": mask,
        "smoothness_um": float(smoothness_um),
        "matches": int(matches),
    }
    return _Call(
        mode=mode_of(fit, bool(rigid)),
        section_image=section_image,
        atlas_image=atlas_image,
        mask=mask,
        smoothness_um=float(smoothness_um),
        matches=int(matches),
        view=view,
        options=options,
        settings=settings,
    )


def _read_sections(
    ctx: ToolContext,
    call: _Call,
    sections: list[str],
    weights: Mapping[str, np.ndarray] | None = None,
) -> tuple[list[dict[str, object]], list[_Ready], list[tuple[str, Refused]]]:
    """Read every section's pair; a section that cannot start has its refusal as a
    row. *weights* are a script's section masks by section, in place of a saved
    mask's."""
    rows: list[dict[str, object]] = []
    ready: list[_Ready] = []
    refused_by: list[tuple[str, Refused]] = []
    for name in sections:
        view_of = ctx.section(name)
        frame = blocks.frame_for(ctx, view_of.id, call.atlas_image, call.section_image)
        plane_image, resolved = blocks.atlas_plane(frame, call.atlas_image)
        refused = _refusal(view_of, frame, call.mode)
        if refused is not None:
            rows.append({"id": view_of.id, **refused.payload()})
            refused_by.append((view_of.id, refused))
            continue
        own = None if weights is None else weights.get(view_of.id)
        held = None if own is not None else blocks.section_mask(ctx, view_of.id, call.mask)
        on_grid = call.mode == engine.WARP and frame.applied_map is not None
        pair = pair_inputs(
            frame,
            plane_image,
            weights=(
                np.asarray(own, np.float32)
                if own is not None
                else None
                if held is None
                else np.asarray(held.weights, np.float32)
            ),
            on_grid=on_grid,
            smoothness_um=call.smoothness_um,
        )
        inputs = blocks.inputs_block(
            ctx,
            frame,
            section_image=call.section_image,
            atlas_image=call.atlas_image,
            resolved=resolved,
            mask=held,
            brightness=BRIGHTNESS,
        )
        ready.append(_Ready(view_of.id, frame, pair, inputs, resolved))
    return rows, ready, refused_by


def transform_proposal(
    ctx: ToolContext, call: _Call, section: _Ready, matrix: np.ndarray, note: str
) -> Proposal:
    """The section's transform SPOmiAlign fitted, as a proposal not written."""
    pair = section.pair
    to_native = (pair.from_canvas @ engine.homogeneous(matrix) @ pair.to_canvas)[:2]
    return ctx.section(section.sid).transform_from(
        to_native, note=note, images=(call.section_image,), digest=section.frame.digest
    )


def warp_proposal(
    ctx: ToolContext,
    call: _Call,
    section: _Ready,
    got: engine.EngineAnswer,
    note: str,
    engine_settings: Mapping[str, Any],
) -> Proposal:
    """The section's deformation SPOmiAlign fitted, as a proposal not written."""
    assert got.matrix is not None and got.residual is not None
    pair = section.pair
    native = _full_map(section.frame, pair, got.matrix, got.residual)
    return ctx.section(section.sid).deformation_from(
        native,
        digest=section.frame.digest if call.mode == engine.WARP else None,
        note=note,
        meta={"inputs": section.inputs, "estimated": None},
        start="current" if pair.on_grid else "linear",
        settings=call.settings,
        engine_settings=dict(engine_settings),
        engine_version=ENGINE_VERSION,
    )


def proposals(
    ctx: ToolContext,
    options: Options,
    sections: list[str],
    *,
    fit: str,
    rigid: bool,
    section_image: str,
    atlas_image: str,
    mask: str,
    smoothness_um: float,
    matches: int,
    weights: Mapping[str, np.ndarray] | None = None,
) -> tuple[list[Proposal], list[tuple[str, Refused]]]:
    """SPOmiAlign on *sections* as proposals not written, and each section that
    gave none with its refusal: what ``langslice.engines._spomialign`` returns.
    ``fit`` ``both`` is refused: its warp holds on the transform it fits, so
    write the transform first and fit the warp on it."""
    if fit == "both":
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            'fit "both" is not proposed in one call: propose fit "transform", write it, '
            'then propose fit "warp"',
        )
    call = _call(
        options,
        fit,
        rigid,
        section_image,
        atlas_image,
        mask,
        smoothness_um,
        matches,
        False,
        sections,
    )
    _rows, ready, failed = _read_sections(ctx, call, sections, weights)
    made: list[Proposal] = []
    if not ready:
        return made, failed
    run = _engine(options, call.mode, call.matches, [section.pair for section in ready])
    for section, got in zip(ready, run.answers, strict=True):
        if got.error or got.matrix is None or (call.mode == engine.WARP and got.residual is None):
            failed.append((section.sid, Refused(RefusalCode.FIT_FAILED, got.error or "no fit")))
            continue
        note = f"SPOmiAlign {call.mode}, atlas {section.resolved}, {got.pairs} pairs"
        if call.mode == engine.WARP:
            settings = {"matcher": MATCHER, "mode": call.mode, "matches": call.matches}
            made.append(warp_proposal(ctx, call, section, got, note, settings))
        else:
            made.append(transform_proposal(ctx, call, section, got.matrix, note))
    return made, failed
