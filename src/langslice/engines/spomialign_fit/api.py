"""SPOmiAlign as a script calls it: ``langslice.engines.spomialign``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.image import Image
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
from langslice.engines.channels import named
from langslice.engines.devices import AUTO, fits_on_gpu
from langslice.engines.pixels import sample_pixels
from langslice.engines.spomialign_fit import engine, matching
from langslice.engines.spomialign_fit.canvas import Pair, pair_inputs
from langslice.job.given_images import picked
from langslice.job.registration import Failed, Registration, Registrations, digest_now
from langslice.job.section import Section
from langslice.runtime import executor

ENGINE_VERSION = "SPOmiAlign c7f8b7a"
MATCHER = "RoMa roma_outdoor, coarse resolution 560"
OWN_MATCHES = "the script's own matches"
BRIGHTNESS = "8-bit, Nissl rendered dark on white"
FITS = ("transform", "warp")
STARTS = ("current", "linear")


@dataclass(frozen=True)
class _Ready:
    """One section ready to match: it, its digest as read, the pair SPOmiAlign sees, its ``inputs``
    block, the atlas image used and the plane's native pixels in atlas micrometres (``plane``).
    """

    section: Section
    digest: str
    pair: Pair
    inputs: dict[str, Any]
    resolved: str
    plane: Image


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


def _match(matches: int, device: str, pair: Pair) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match one section's pair in the engine service, or here without one."""
    try:
        return executor.run(
            engine.match_pair,
            pair.engine_pair(),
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
    section_image: Any,
    atlas_image: Any,
    smoothness_um: float,
    atlas_window: tuple[float, float],
    max_match_shift_um: float | None,
    initial_transform: str,
) -> _Ready:
    """The section's pair."""
    digest = digest_now(section.reach, section.reach.records.get(section.id))
    plane_image = blocks.atlas_plane_image(section, atlas_image)
    resolved = blocks.atlas_name(section, atlas_image)
    stain = blocks.section_rgb(section, section_image)
    label, weights = section_mask(mask, section)
    labels = np.asarray(blocks.moving_image(section, "annotation").array)
    applied = None
    if mode == engine.WARP and initial_transform == "current":
        applied = blocks.applied_map(section)
    pair = pair_inputs(
        section,
        stain,
        plane_image.array,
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
    return _Ready(section, digest, pair, inputs, resolved, plane_image)


def _apply(matrix: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Points *xy* ``(n, 2)`` through the 3 x 3 affine *matrix*."""
    return xy @ matrix[:2, :2].T + matrix[:2, 2]


def _outside(
    ready: _Ready, atlas_grid: np.ndarray, section_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Matches on the matcher's grid as the section's image file pixels and atlas micrometres.

    On the fixed image grid the deformation is read with its edge carried on linearly, since the
    canvas reaches half a pixel past the grid's outer pixel centres."""
    pair = ready.pair
    from_grid = engine.grid_maps(pair.engine_pair())[1]
    native = _apply(pair.from_canvas @ from_grid, atlas_grid)
    if pair.applied is not None:
        edged = np.pad(pair.applied, ((1, 1), (1, 1), (0, 0)), mode="reflect", reflect_type="odd")
        native = sample_pixels(edged, native + 1.0)
    fixed_px = _apply(np.linalg.inv(pair.to_canvas), _apply(from_grid, section_grid))
    section_xy = ready.section.transform_points(fixed_px, src="fixed", dst="file")
    return section_xy, ready.plane.index_to_physical(native)


def _on_grid(ready: _Ready, given: Any) -> tuple[np.ndarray, np.ndarray]:
    """A script's own pairs (image file pixels, atlas micrometres) as matches on the matcher's grid:
    the atlas ends and the section ends."""
    pair = ready.pair
    section_xy = np.asarray(given[0], dtype=np.float64)
    atlas_um = np.asarray(given[1], dtype=np.float64)
    if pair.on_grid:
        under = ready.section.from_atlas_um(atlas_um, grid="fixed")
    else:
        under = ready.plane.physical_to_index(atlas_um)
    fixed_px = ready.section.transform_points(section_xy, src="file", dst="fixed")
    to_grid = engine.grid_maps(pair.engine_pair())[0]
    atlas_grid = _apply(to_grid @ np.linalg.inv(pair.from_canvas), under)
    return atlas_grid, _apply(to_grid @ pair.to_canvas, fixed_px)


def _check_matching(initial_transform: str, max_match_shift_um: float | None, matches: int) -> None:
    """Refuse a start, a shift limit or a count of matches the matching cannot take."""
    if initial_transform not in STARTS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"initial_transform is one of {', '.join(STARTS)}; got {initial_transform!r}",
        )
    if max_match_shift_um is not None and not float(max_match_shift_um) > 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "max_match_shift_um is above 0, or None")
    if int(matches) < engine.MIN_MATCHES:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"matches is at least {engine.MIN_MATCHES}")


def spomialign_matches(
    section: Section,
    *,
    mask: Any = None,
    section_image: Any = "preprocessed",
    atlas_image: Any = "nissl",
    matches: int = 5000,
    max_match_shift_um: float | None = None,
    initial_transform: str = "current",
    atlas_window: tuple[float, float] = (0.5, 99.5),
    device: str = AUTO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SPOmiAlign's matching step alone: RoMa's matches between *section* at its written
    placement and its atlas plane, ``(section_xy, atlas_um, certainty)``: ``(n, 2)`` image file
    pixels, ``(n, 3)`` atlas micrometres and ``(n,)`` RoMa's certainty weighted by the section's
    edges, most confident first.

    The matches are the ones :func:`spomialign` fits with the same arguments: the first *matches*
    that *mask*, the marked damage and *max_match_shift_um* leave. Filter, weigh or add to them
    and fit them with ``spomialign(..., landmarks=)``, or give the first two entries to another
    fit (STalign's ``landmarks=`` reads a third entry as each pair's spread in micrometres, not a
    certainty). *initial_transform* ``"current"`` matches through the section's deformation,
    ``"linear"`` on its linear placement alone; the other arguments are :func:`spomialign`'s.
    """
    _check_matching(initial_transform, max_match_shift_um, matches)
    refusal = _refusal(section, engine.WARP)
    if refusal is not None:
        raise refusal
    window = (float(atlas_window[0]), float(atlas_window[1]))
    plane = section.slice_plane
    ready = _ready(
        section,
        engine.WARP,
        for_section(mask, section),
        section_image=picked(section_image, section, plane),
        atlas_image=picked(atlas_image, section, plane),
        smoothness_um=1.0,
        atlas_window=window,
        max_match_shift_um=None if max_match_shift_um is None else float(max_match_shift_um),
        initial_transform=initial_transform,
    )
    _load(device)
    atlas_grid, section_grid, certainty = _match(int(matches), device, ready.pair)
    section_xy, atlas_um = _outside(ready, atlas_grid, section_grid)
    return section_xy, atlas_um, certainty


@plain_numbers
def spomialign(
    sections: Any,
    *,
    fit: str = "transform",
    rigid: bool = False,
    mask: Any = None,
    section_image: Any = "preprocessed",
    atlas_image: Any = "nissl",
    smoothness_um: float = 150.0,
    matches: int = 5000,
    max_match_shift_um: float | None = None,
    initial_transform: str = "current",
    atlas_window: tuple[float, float] = (0.5, 99.5),
    landmarks: Mapping[str, Any] | None = None,
    device: str = AUTO,
) -> Registrations:
    """SPOmiAlign (feature matching with RoMa) on each section at its written placement, in one
    model load, as registrations not written. :func:`spomialign_matches` gives the matches alone,
    and *landmarks* fits matches from anywhere instead of RoMa's.

    - *fit*: ``transform`` (an affine, or rigid with *rigid*) or ``warp`` (a deformation, on what
      *initial_transform* names).
    - *section_image*, *atlas_image*: names, or images of your own as ``register`` takes them (a
      fixed image grid array or an ``Image`` in the section's millimetres, 0..255 as
      ``section.image`` gives, one grey channel; an atlas-grid volume or an ``Image`` in atlas
      micrometres), or a dict of them by section id or a callable ``f(section, plane)``.
    - *mask*: a ``SectionMask``, a fixed image grid array or a dict of them by section id; matches
      outside it are dropped.
    - *matches*: how many of the most confident matches are fitted.
    - *landmarks*: ``{section id: (section_xy, atlas_um)}``, a section's own matches (``(n, 2)``
      image file pixels and ``(n, 3)`` atlas micrometres, one row per pair, most confident first;
      a third entry, such as :func:`spomialign_matches`'s certainty, is not read). They are fitted
      as RoMa's are (*mask*, the marked damage and *max_match_shift_um* drop pairs, the first
      *matches* of the rest are fitted) and no model is loaded for them; a section left out is
      matched by RoMa.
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
    own = dict(landmarks or {})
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
    _check_matching(initial_transform, max_match_shift_um, matches)
    if not float(smoothness_um) > 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "smoothness_um is above 0")
    mode = engine.WARP if fit == "warp" else engine.RIGID if rigid else engine.AFFINE
    window = (float(atlas_window[0]), float(atlas_window[1]))
    shift_um = None if max_match_shift_um is None else float(max_match_shift_um)
    masks = {section.id: for_section(mask, section) for section in held}
    refused: list[Failed] = []
    able: list[Section] = []
    for section in held:
        refusal = _refusal(section, mode) or blocks.point_pairs_refusal(
            section, own.get(section.id), "certainty"
        )
        if refusal is not None:
            refused.append(Failed(section.id, None, None, refusal))
            continue
        plane = section.slice_plane
        given_atlas = picked(atlas_image, section, plane)
        given_section = picked(section_image, section, plane)
        if isinstance(given_atlas, str):
            blocks.resolved_name(section, given_atlas)
        if isinstance(given_section, str):
            blocks.image_reference(section, given_section)
        section_mask(masks[section.id], section)
        able.append(section)
    if not able:
        return Registrations((), tuple(refused))
    settings = {
        "fit": fit,
        "rigid": bool(rigid),
        "section_image": named(section_image),
        "atlas_image": named(atlas_image),
        "mask": NO_MASK if all(masks[section.id] is None for section in able) else SCRIPT_MASK,
        "smoothness_um": float(smoothness_um),
        "matches": int(matches),
        "max_match_shift_um": shift_um,
        "initial_transform": initial_transform,
        "atlas_window": list(window),
    }

    def fitted(section: Section, _position_mm: float | None, _angles: Any) -> Registration:
        plane = section.slice_plane
        ready = _ready(
            section,
            mode,
            masks[section.id],
            section_image=picked(section_image, section, plane),
            atlas_image=picked(atlas_image, section, plane),
            smoothness_um=float(smoothness_um),
            atlas_window=window,
            max_match_shift_um=shift_um,
            initial_transform=initial_transform,
        )
        given = own.get(section.id)
        if given is None:
            got = _run(mode, int(matches), device, ready.pair)
            note = f"SPOmiAlign {mode}, atlas {ready.resolved}, {got.pairs} pairs"
        else:
            atlas_grid, section_grid = _on_grid(ready, given)
            got = engine.fit_matches(
                ready.pair.engine_pair(), atlas_grid, section_grid, mode=mode, top_k=int(matches)
            )
            note = f"SPOmiAlign {mode} on the script's own matches, {got.pairs} pairs"
        if got.error or got.matrix is None or (mode == engine.WARP and got.residual is None):
            raise RefusedError(RefusalCode.FIT_FAILED, got.error or "no fit")
        if mode == engine.WARP:
            matcher = MATCHER if given is None else OWN_MATCHES
            return _warp_registration(
                ready, got, note, settings, matches=int(matches), matcher=matcher
            )
        return _transform_registration(ready, got.matrix, note)

    if any(section.id not in own for section in able):
        _load(device)
    at_once = SECTIONS_AT_ONCE if fits_on_gpu(device) else 1
    made = fit_each(able, candidate_planes(None), fitted, at_once=at_once, engine="spomialign")
    return Registrations(made, [*refused, *made.failed])


def _transform_registration(ready: _Ready, matrix: np.ndarray, note: str) -> Registration:
    """The section's transform SPOmiAlign fitted, as a registration not written."""
    pair = ready.pair
    to_native = (pair.from_canvas @ engine.homogeneous(matrix) @ pair.to_canvas)[:2]
    image = ready.inputs["section_image"]["name"]
    images = (image,) if isinstance(image, str) and image in ready.section.image_names else ()
    return ready.section.transform_from(to_native, note=note, images=images, digest=ready.digest)


def _warp_registration(
    ready: _Ready,
    got: engine.EngineAnswer,
    note: str,
    settings: Mapping[str, Any],
    *,
    matches: int,
    matcher: str,
) -> Registration:
    """The section's deformation SPOmiAlign fitted, as a registration not written."""
    assert got.matrix is not None and got.residual is not None
    native = _full_map(ready.section, ready.pair, got.matrix, got.residual)
    return ready.section.deformation_from(
        native,
        digest=ready.digest,
        note=note,
        meta={"inputs": ready.inputs, "estimated": None},
        initial_transform="current" if ready.pair.on_grid else "linear",
        settings=settings,
        engine_settings={"matcher": matcher, "mode": engine.WARP, "matches": matches},
        engine_version=ENGINE_VERSION,
    )
