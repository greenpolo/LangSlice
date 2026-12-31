"""SPOmiAlign as a script calls it: ``langslice.engines.spomialign``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np

from langslice.core.atlas.images import resolve_image
from langslice.core.failures import ENGINE_FAILURES
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.engines.devices import AUTO, fits_on_gpu
from langslice.engines.registration import fit_each, sections_of
from langslice.engines.spomialign_fit import engine, matching
from langslice.engines.spomialign_fit.canvas import (
    AtlasImage,
    CanvasSettings,
    Pair,
    SectionImage,
    atlas_plane_image,
    pair_inputs,
    sample_pixels,
    section_rgb,
)
from langslice.job.registration import Failed, Registration, Registrations, digest_now
from langslice.job.section import Section
from langslice.runtime import executor

ENGINE_VERSION = "SPOmiAlign c7f8b7a"

Fit = Literal["affine", "rigid", "warp"]
Start = Literal["current", "linear"]
FITS: tuple[Fit, ...] = ("affine", "rigid", "warp")
STARTS: tuple[Start, ...] = ("current", "linear")

SECTIONS_AT_ONCE = 4
"""Sections of a call worked on together on a GPU: one is matched while the others' canvases,
fills and records are made on the CPU, which takes about twice as long as the matching. Without a
GPU the matching is nearly all of a section's time and one section is worked on at a time."""


def _run(mode: engine.Mode, matches: int, device: str, pair: Pair) -> engine.EngineAnswer:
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
    """Load the matcher where :func:`_run` will use it; refused when its weights
    are missing and cannot be downloaded, or for any other failure."""
    absent = matching.weights_missing()
    try:
        executor.run(engine.load, device, cost=executor.Cost(cpu=0))
    except ENGINE_FAILURES as error:
        missing = [name for name in matching.weights_missing() if name in absent]
        if missing:
            raise RefusedError(
                "SPOmiAlign's matcher weights are not in torch's "
                "hub cache and could not be downloaded: "
                + ", ".join(matching.WEIGHTS[name] for name in missing)
                + ". Use another method, or ask the user to install it.",
            ) from error
        raise _did_not_run(error) from error


def _did_not_run(error: BaseException) -> RefusedError:
    """The refusal of a run that ended in *error*."""
    first = str(error).strip().splitlines()[:1] or ["no message"]
    return RefusedError(f"SPOmiAlign did not run: {type(error).__name__}: {first[0]}")


def _to_native(pair: Pair, canvas_xy: np.ndarray) -> np.ndarray:
    """Target-canvas points (2 x N) as native atlas px (2 x N)."""
    grid = (pair.from_canvas @ np.vstack([canvas_xy, np.ones(canvas_xy.shape[1])]))[:2]
    if pair.applied is None:
        return grid
    return sample_pixels(pair.applied, grid.T).T


def _full_map(section: Section, pair: Pair, warp: engine.WarpFit) -> np.ndarray:
    """Native atlas px of every fixed image grid pixel under SPOmiAlign's full map."""
    gw, gh = section.fixed_size
    ys, xs = np.mgrid[0:gh, 0:gw]
    u = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]).astype(np.float64)
    c = (pair.to_canvas @ u)[:2]
    linear = engine.homogeneous(warp.matrix)
    moved = linear[:2, :2] @ c + linear[:2, 2:3]
    cx = c[0].reshape(gh, gw).astype(np.float32)
    cy = c[1].reshape(gh, gw).astype(np.float32)
    for axis in range(2):
        moved[axis] += cv2.remap(
            np.ascontiguousarray(warp.residual[..., axis]),
            cx,
            cy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        ).ravel()
    return _to_native(pair, moved).T.reshape(gh, gw, 2)


def _refusal(section: Section, fit: Fit) -> RefusedError | None:
    """Why *fit* cannot start on this section, before the engine runs."""
    if section.affine is None:
        return RefusedError(
            "SPOmiAlign starts from the section's placement: give it a transform first",
        )
    if fit != "warp" and section.reach.section(section.id).deformation:
        return RefusedError(
            "this fit would write a new transform, which clears the "
            'section\'s deformation; fit "warp" to build on it',
        )
    return None


def _check_matching(initial_transform: str, max_match_shift_um: float | None, matches: int) -> None:
    """Refuse a start, a shift limit or a count of matches the matching cannot take."""
    if initial_transform not in STARTS:
        raise RefusedError(
            f"initial_transform is one of {', '.join(STARTS)}; got {initial_transform!r}",
        )
    if max_match_shift_um is not None and not float(max_match_shift_um) > 0:
        raise RefusedError("max_match_shift_um is above 0, or None")
    if int(matches) < engine.MIN_MATCHES:
        raise RefusedError(f"matches is at least {engine.MIN_MATCHES}")


def _atlas_name(section: Section, image: AtlasImage) -> str:
    """The atlas image *image* reads (``nissl`` resolves to the atlas's own), or the type of
    one of your own; refused for a name the atlas lacks."""
    if not isinstance(image, str):
        return type(image).__name__
    try:
        return resolve_image(section.reach.run.workspace.atlas, image)
    except ValueError as exc:
        raise RefusedError(str(exc)) from exc


@plain_numbers
def spomialign(
    sections: Section | Sequence[Section],
    *,
    fit: Fit = "affine",
    mask: np.ndarray | None = None,
    section_image: SectionImage = "preprocessed",
    atlas_image: AtlasImage = "nissl",
    smoothness_um: float = 150.0,
    matches: int = 5000,
    max_match_shift_um: float | None = None,
    initial_transform: Start = "current",
    atlas_window: tuple[float, float] = (0.5, 99.5),
    device: str = AUTO,
) -> Registrations:
    """SPOmiAlign (feature matching with RoMa) on each section at its written placement, in one
    model load, as registrations not written. Every argument holds for every section; a setting
    of one section's own is a call of its own.

    - *fit*: ``affine`` or ``rigid`` (the section's transform) or ``warp`` (a deformation, on
      what *initial_transform* names).
    - *section_image*, *atlas_image*: names, or images of your own as ``register`` takes them (a
      fixed image grid array or an ``Image`` in the section's millimetres, 0..255 as
      ``section.image`` gives, one grey channel: a cell-density image fits as a stain does; an
      atlas-grid volume or an ``Image`` in atlas micrometres).
    - *mask*: a fixed image grid array (bool, or weights in 0..1); matches outside it are
      dropped. The section's marked damage is always left out.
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
        raise RefusedError(f"fit is one of {', '.join(FITS)}; got {fit!r}")
    _check_matching(initial_transform, max_match_shift_um, matches)
    if not float(smoothness_um) > 0:
        raise RefusedError("smoothness_um is above 0")
    settings = CanvasSettings(
        smoothness_um=float(smoothness_um),
        atlas_window=(float(atlas_window[0]), float(atlas_window[1])),
        max_match_shift_um=None if max_match_shift_um is None else float(max_match_shift_um),
    )
    refused: list[Failed] = []
    able: list[Section] = []
    for section in held:
        refusal = _refusal(section, fit)
        if refusal is None:
            able.append(section)
        else:
            refused.append(Failed(section.id, None, None, refusal))
    if not able:
        return Registrations((), refused)

    def fitted(section: Section) -> Registration:
        from langslice.job.atlas import Atlas
        from langslice.job.masks import mask_weights

        reach = section.reach
        digest = digest_now(reach, reach.records.get(section.id))
        name = _atlas_name(section, atlas_image)
        labels = Atlas(reach.run, reach.records).reslice(section.slice_plane, "annotation")
        warp_on_current = fit == "warp" and initial_transform == "current"
        applied = section.native_xy() if warp_on_current and section.deformation else None
        pair = pair_inputs(
            section,
            section_rgb(section, section_image),
            atlas_plane_image(section, atlas_image),
            np.asarray(labels.array),
            weights=None if mask is None else mask_weights(mask, section),
            applied=None if applied is None else np.asarray(applied, np.float32),
            settings=settings,
        )
        match _run(fit, int(matches), device, pair):
            case engine.NoFit(error=error):
                raise RefusedError(error)
            case engine.LinearFit(pairs=pairs, matrix=matrix):
                to_native = (pair.from_canvas @ engine.homogeneous(matrix) @ pair.to_canvas)[:2]
                images = (
                    (section_image,)
                    if isinstance(section_image, str) and section_image in section.image_names
                    else ()
                )
                return section.transform_from(
                    to_native,
                    note=f"SPOmiAlign {fit}, atlas {name}, {pairs} pairs",
                    images=images,
                    digest=digest,
                )
            case engine.WarpFit(pairs=pairs) as warp:
                from langslice.job.registration import map_registration

                return map_registration(
                    reach,
                    reach.records.get(section.id),
                    _full_map(section, pair, warp),
                    digest=digest,
                    note=f"SPOmiAlign warp, atlas {name}, {pairs} pairs",
                    start="current" if pair.on_grid else "linear",
                    engine_version=ENGINE_VERSION,
                )

    _load(device)
    at_once = SECTIONS_AT_ONCE if fits_on_gpu(device) else 1
    made = fit_each(able, fitted, at_once=at_once, engine="spomialign")
    return Registrations(made, [*refused, *made.failed])
