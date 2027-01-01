"""SPOmiAlign as a script calls it: ``langslice.engines.spomialign``, and the canvas it sees."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import cv2
import numpy as np

from langslice.core.atlas.atlas import resolve_image
from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.image import Image
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.engines.registration import AUTO, fit_each, fits_on_gpu, sections_of
from langslice.engines.spomialign_fit import engine
from langslice.engines.spomialign_fit.engine import EnginePair, Mode, WarpFit
from langslice.job.given_images import fixed_on_grid, moving_on_plane
from langslice.job.registration import Failed, Registration, Registrations, digest_now
from langslice.job.section import Section
from langslice.runtime import executor

ENGINE_VERSION = "SPOmiAlign c7f8b7a"
CANVAS_EDGE = 1536
SECTIONS_AT_ONCE = 4
"""Sections a GPU call works on at once: one matched while the CPU draws others' canvases."""

Start = Literal["current", "linear"]
SectionImage = str | Image | np.ndarray
AtlasImage = str | Image | np.ndarray


@dataclass(frozen=True)
class Pair:
    """The engine's *pair*, its canvas from fixed grid px and back to native px (via *applied*)."""

    pair: EnginePair
    to_canvas: np.ndarray
    from_canvas: np.ndarray
    applied: np.ndarray | None


def _read(
    image: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    fill: float | None = None,
    nearest: bool = False,
) -> np.ndarray:
    """*image* read at the pixel maps *xs*, *ys*: *fill* off it, or its edge carried on."""
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    held = np.ascontiguousarray(image)
    if fill is None:
        return cv2.remap(held, xs, ys, flags, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(held, xs, ys, flags, borderMode=cv2.BORDER_CONSTANT, borderValue=(fill,) * 4)


def _section_rgb(section: Section, image: SectionImage) -> np.ndarray:
    """The section image on the fixed image grid as three equal uint8 planes."""
    if isinstance(image, str):
        grey = np.asarray(section.image(image).array).astype(np.uint8)
    else:
        values = np.asarray(fixed_on_grid(image, section).array, dtype=np.float64)
        if values.ndim != 2:
            raise RefusedError(
                f"{section.id}: the section image is one grey channel on the fixed image grid; "
                f"got {values.shape}"
            )
        grey = np.clip(values, 0.0, 255.0).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


def _atlas_picture(
    section: Section, image: AtlasImage, labels: np.ndarray, window: tuple[float, float]
) -> np.ndarray:
    """The atlas image as a brightfield Nissl plate, the *window* percentiles to black and white."""
    plane = np.asarray(moving_on_plane(image, section, section.slice_plane).array, np.float32)
    inside = labels > 0
    lo, hi = np.percentile(plane[inside] if inside.any() else plane.ravel(), list(window))
    scaled = np.clip((plane - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return np.repeat((255 * (1.0 - scaled)).astype(np.uint8)[..., None], 3, axis=2)


def _pair(
    section: Section,
    stain: np.ndarray,
    picture: np.ndarray,
    weights: np.ndarray | None,
    *,
    applied: np.ndarray | None,
    smoothness_um: float,
    max_match_shift_um: float | None,
) -> Pair:
    """*stain* and *picture* on the atlas plane, or the fixed grid with *applied*, damage out."""
    from langslice.job.masks import damage_margin_um, damage_mask

    zone = np.zeros(picture.shape[:2], bool)
    if section.damaged_regions:
        picture[damage_mask(section)] = 255
        zone = damage_mask(section, margin_um=damage_margin_um(section))
    placed = np.linalg.inv(np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]]))
    plane_um = float(np.mean(section.plane.px_um))
    rows, cols = (picture if applied is None else applied).shape[:2]
    k = max(1, round(CANVAS_EDGE / max(rows, cols)))
    size = (cols * k, rows * k)
    scale = engine.resize_map((cols, rows), size)
    inside: np.ndarray | None
    if applied is not None:
        xs, ys = applied[..., 0], applied[..., 1]
        plate = _read(picture, xs, ys, fill=255.0)
        damage = _read(zone.astype(np.uint8), xs, ys, fill=0.0, nearest=True)
        source = cv2.resize(stain, size, interpolation=cv2.INTER_LINEAR)
        inside = None if weights is None else cv2.resize(weights, size) >= 0.5
        to_canvas = scale
        um_per_px = plane_um / float(np.sqrt(abs(np.linalg.det(placed[:2, :2])))) / k
    else:
        to_grid = (placed @ np.linalg.inv(scale))[:2]
        border = np.concatenate([stain[0], stain[-1], stain[:, 0], stain[:, -1]])
        source = cv2.warpAffine(
            stain,
            to_grid,
            size,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=tuple(float(v) for v in np.median(border, axis=0)),
        )
        inside = (
            None
            if weights is None
            else cv2.warpAffine(
                weights,
                to_grid,
                size,
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            >= 0.5
        )
        plate, damage = picture, zone.astype(np.uint8)
        to_canvas = scale @ np.linalg.inv(placed)
        um_per_px = plane_um / k
    work_um = um_per_px * float(np.mean([size[0] / engine.W, size[1] / engine.H]))
    pair = EnginePair(
        np.asarray(cv2.resize(plate, size, interpolation=cv2.INTER_LINEAR), np.uint8),
        np.asarray(source, np.uint8),
        ~cv2.resize(damage, size, interpolation=cv2.INTER_NEAREST).astype(bool),
        smoothness_um / work_um,
        inside,
        None if max_match_shift_um is None else max_match_shift_um / um_per_px,
    )
    return Pair(pair, to_canvas, np.linalg.inv(scale), applied)


def _full_map(section: Section, pair: Pair, warp: WarpFit) -> np.ndarray:
    """Native atlas px of every fixed image grid px under SPOmiAlign's full map."""
    gw, gh = section.fixed_size
    ys, xs = np.mgrid[0:gh, 0:gw]
    c = (pair.to_canvas @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]))[:2]
    linear = engine.homogeneous(warp.matrix)
    moved = linear[:2, :2] @ c + linear[:2, 2:3]
    cx, cy = (c[axis].reshape(gh, gw).astype(np.float32) for axis in range(2))
    for axis in range(2):
        moved[axis] += _read(warp.residual[..., axis], cx, cy, fill=0.0).ravel()
    grid = (pair.from_canvas @ np.vstack([moved, np.ones(moved.shape[1])]))[:2]
    if pair.applied is not None:
        gx, gy = (grid[axis].reshape(gh, gw).astype(np.float32) for axis in range(2))
        grid = np.stack([_read(pair.applied[..., k], gx, gy).ravel() for k in range(2)])
    return grid.T.reshape(gh, gw, 2)


def _run(mode: Mode, matches: int, device: str, pair: Pair) -> engine.EngineAnswer:
    """The engine on one pair, in the engine service or here."""
    try:
        task = functools.partial(
            engine.fit_pair, pair.pair, mode=mode, top_k=matches, device_name=device
        )
        return executor.run(task, cost=executor.Cost(cpu=0))
    except ENGINE_FAILURES as error:
        raise _did_not_run(error) from error


def _did_not_run(error: BaseException) -> RefusedError:
    first = str(error).strip().splitlines()[:1] or ["no message"]
    return RefusedError(f"SPOmiAlign did not run: {type(error).__name__}: {first[0]}")


def _load(device: str) -> None:
    """Load the matcher where :func:`_run` uses it; refused when its weights cannot be had."""
    absent = engine.weights_missing()
    try:
        executor.run(functools.partial(engine.load, device), cost=executor.Cost(cpu=0))
    except ENGINE_FAILURES as error:
        missing = [name for name in engine.weights_missing() if name in absent]
        if missing:
            raise RefusedError(
                "SPOmiAlign's matcher weights are not in torch's hub cache and could not be "
                f"downloaded: {', '.join(engine.WEIGHTS[name] for name in missing)}. Use "
                "another method, or ask the user to install it."
            ) from error
        raise _did_not_run(error) from error


def _check_matching(initial_transform: str, max_match_shift_um: float | None, matches: int) -> None:
    """Refuse a start, a shift limit or a count of matches the matching cannot take."""
    if initial_transform not in ("current", "linear"):
        raise RefusedError(f"initial_transform is current or linear; got {initial_transform!r}")
    if max_match_shift_um is not None and not float(max_match_shift_um) > 0:
        raise RefusedError("max_match_shift_um is above 0, or None")
    if int(matches) < engine.MIN_MATCHES:
        raise RefusedError(f"matches is at least {engine.MIN_MATCHES}")


def _able(held: Sequence[Section], fit: Mode) -> tuple[list[Section], list[Failed]]:
    """The sections *fit* can start from, and the others refused saying why."""
    refused: list[Failed] = []
    able: list[Section] = []
    for section in held:
        if section.affine is None:
            why = "SPOmiAlign starts from the section's placement: give it a transform first"
        elif fit != "warp" and section.deformation:
            why = (
                "this fit would write a new transform, which clears the section's deformation; "
                'fit "warp" to build on it'
            )
        else:
            able.append(section)
            continue
        refused.append(Failed(section.id, None, None, RefusedError(why)))
    return able, refused


@plain_numbers
def spomialign(
    sections: Section | Sequence[Section],
    *,
    fit: Mode = "affine",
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
    """SPOmiAlign (feature matching with RoMa) on each section from its written placement, in
    one model load, as registrations not written: a transform (``fit`` ``affine`` or ``rigid``)
    or a warp (``warp``) on the registration (``initial_transform="current"``) or the linear
    placement (``"linear"``). Marked damage is always left out. The arguments are in
    ``ENGINES.md``.
    """
    held = sections_of(sections)
    if fit not in get_args(Mode):
        raise RefusedError(f"fit is one of {', '.join(get_args(Mode))}; got {fit!r}")
    _check_matching(initial_transform, max_match_shift_um, matches)
    if not float(smoothness_um) > 0:
        raise RefusedError("smoothness_um is above 0")
    window = (float(atlas_window[0]), float(atlas_window[1]))
    shift_um = None if max_match_shift_um is None else float(max_match_shift_um)
    able, refused = _able(held, fit)
    if not able:
        return Registrations((), refused)
    name = type(atlas_image).__name__
    if isinstance(atlas_image, str):
        try:
            name = resolve_image(able[0].reach.run.workspace.atlas, atlas_image)
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc

    def fitted(section: Section) -> Registration:
        from langslice.job.atlas import Atlas
        from langslice.job.masks import mask_weights
        from langslice.job.registration import FitFacts, map_registration

        reach = section.reach
        digest = digest_now(reach, reach.records.get(section.id))
        labels = Atlas(reach.run, reach.records).reslice(section.slice_plane, "annotation")
        on_current = fit == "warp" and initial_transform == "current" and section.deformation
        applied = np.asarray(section.native_xy(), np.float32) if on_current else None
        pair = _pair(
            section,
            _section_rgb(section, section_image),
            _atlas_picture(section, atlas_image, np.asarray(labels.array), window),
            None if mask is None else mask_weights(mask, section),
            applied=applied,
            smoothness_um=float(smoothness_um),
            max_match_shift_um=shift_um,
        )
        match _run(fit, int(matches), device, pair):
            case engine.NoFit(error=error):
                raise RefusedError(error)
            case engine.LinearFit(pairs=pairs, matrix=matrix):
                to_native = pair.from_canvas @ engine.homogeneous(matrix) @ pair.to_canvas
                note = f"SPOmiAlign {fit}, atlas {name}, {pairs} pairs"
                return section.transform_from(to_native[:2], note=note, digest=digest)
            case engine.WarpFit(pairs=pairs) as warp:
                return map_registration(
                    reach,
                    reach.records.get(section.id),
                    _full_map(section, pair, warp),
                    digest=digest,
                    note=f"SPOmiAlign warp, atlas {name}, {pairs} pairs",
                    start="current" if pair.applied is not None else "linear",
                    fit=FitFacts(method="spomialign", version=ENGINE_VERSION),
                )

    _load(device)
    at_once = SECTIONS_AT_ONCE if fits_on_gpu(device) else 1
    made = fit_each(able, fitted, at_once=at_once, engine="spomialign")
    return Registrations(made, [*refused, *made.failed])
