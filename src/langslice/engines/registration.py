"""``langslice.register``: a registration method over sections, and the loop every engine call
runs its sections through."""

from __future__ import annotations

import contextvars
import dataclasses
import itertools
import math
import numbers
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import JsonValue

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    Landmarks,
    Metric,
    RegistrationMethod,
    RegistrationResult,
    channels,
    per_channel,
    resampled,
)
from langslice.core.geometry.transforms import Transform
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.core.sections.mask_shapes import grown
from langslice.engines import estimates
from langslice.job.activity import Work
from langslice.job.given_images import FixedGiven, MovingGiven, fixed_image_from, moving_image_from
from langslice.job.registration import Failed, Registration, Registrations, digest_now
from langslice.runtime import executor
from langslice.runtime.slots import gpu_slots, on_gpu

if TYPE_CHECKING:
    from langslice.job.section import Section

INPUT_FAILURES = (OSError, ValueError)
"""What making a section's images and masks raises for files or arrays that do not fit."""
FIT_FAILURES = (MemoryError, OSError, RuntimeError, ValueError, cv2.error)
"""What a failed fit raises; any other exception is a bug and is raised as it is."""

FAILURE_CHARS = 240

InitialTransform = Transform | Registration | Literal["current"] | None
"""None (the placement), a ``Transform``, a registration holding one, or its deformation too."""

Mask = Image | np.ndarray | None


AUTO = "auto"
GPU = "cuda"


def resolve_device(option: str) -> str:
    """The torch device of *option*: ``cuda`` is ``cuda:0``, ``auto`` that with a GPU or ``cpu``."""
    if option == AUTO:
        import torch

        option = GPU if torch.cuda.is_available() else "cpu"
    return f"{GPU}:0" if option == GPU else option


def fits_on_gpu(device: str = AUTO) -> bool:
    """Whether a fit on *device* runs on a GPU, the engine service's where it runs the fits."""
    there = executor.service_gpu()
    if there is None:
        return on_gpu(resolve_device(device))
    return there.seen if device == AUTO else on_gpu(device)


def parallel_fits(device: str = AUTO) -> int:
    """Sections fitted together on threads: the GPU's slots (the service's), one without a GPU."""
    if not fits_on_gpu(device):
        return 1
    there = executor.service_gpu()
    return gpu_slots() if there is None else there.slots


def tell(line: str) -> None:
    """Write one progress line on standard error, flushed."""
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def sections_of(sections: Section | Sequence[Section]) -> list[Section]:
    """*sections* (a ``Section`` or a list, all of one job) as a list; else refused."""
    from langslice.job.section import Section

    held: list[object] = [sections] if isinstance(sections, Section) else list(sections)
    found = [item for item in held if isinstance(item, Section)]
    if not found or len(found) != len(held):
        raise RefusedError(
            "sections is a Section or a list of them (job.section(name), job.sections)"
        )
    if len({Path(item.reach.run.job.layout.folder).resolve() for item in found}) > 1:
        raise RefusedError("the sections belong to more than one job: call the engine once per job")
    return found


def fit_each(
    sections: Section | Sequence[Section],
    fit: Callable[[Section], Registration],
    *,
    at_once: int = 1,
    engine: str,
    facts: dict[str, JsonValue] | None = None,
) -> Registrations:
    """``fit(section)`` for every section, *at_once* on threads: the registrations and refusals in
    order, logged as a ``Work`` named *engine* (the window shows it) with *facts* on its start."""
    held = sections_of(sections)
    told = Work.start(engine, "fit", held, len(held), **(facts or {}))
    ended = itertools.count(1)

    def one(section: Section) -> Registration | Failed:
        begun = time.monotonic()
        try:
            made: Registration | Failed = fit(section)
            outcome = "done"
        except RefusedError as refusal:
            made = Failed(section.id, None, None, refusal)
            outcome = f"failed: {refusal.message}"
        done = next(ended)
        if len(held) > 1:
            seconds = time.monotonic() - begun
            tell(f"[{engine}] {done}/{len(held)} {section.id} {outcome} in {seconds:.1f} s")
        told.step(section, outcome, done)
        return made

    if at_once <= 1 or len(held) <= 1:
        results = [one(section) for section in held]
    else:
        with ThreadPoolExecutor(min(at_once, len(held)), thread_name_prefix="fit") as pool:
            futures = [pool.submit(contextvars.copy_context().run, one, s) for s in held]
        results = [future.result() for future in futures]
    refused = [made for made in results if isinstance(made, Failed)]
    told.end(failed=len(refused))
    return Registrations([made for made in results if isinstance(made, Registration)], refused)


def _failure(exc: BaseException) -> str:
    """A failed fit's error, its first line cut short; a GPU out of memory said in words."""
    whole = f"{type(exc).__name__}: {exc}".strip()
    first = whole.splitlines()[0].strip()
    if len(first) > FAILURE_CHARS:
        first = first[: FAILURE_CHARS - 3].rstrip() + "..."
    if "out of memory" in whole.lower():
        first += (
            ". The GPU ran out of memory, most likely while another fit held it; "
            "running the call again fits it from the start"
        )
    return first + ("" if first.endswith(".") else ".")


def _initial(value: object, section: Section) -> Transform:
    if value is None:
        return section.transform()
    if isinstance(value, Transform):
        return value
    if isinstance(value, Registration):
        return section.transform(initial_transform=value)
    if value == "current":
        return section.transform(deformation=True)
    raise RefusedError(
        "initial_transform is None, a Transform, a registration of the section (an affine "
        "as section.transform_from(matrix) makes, or a displacement field not yet written, "
        f'such as section.pieces_deformation gives) or "current"; got {type(value).__name__}'
    )


def _fixed_mask(value: Mask, section: Section) -> Image | None:
    """A fixed image grid array (bool, or weights in 0..1) as an ``Image`` there."""
    from langslice.job.masks import mask_weights

    if value is None or isinstance(value, Image):
        return value
    step = section.spacing_mm
    return Image.from_spacing(mask_weights(value, section), (step, step))


def _native(section: Section) -> Image:
    """The section's native atlas plane, annotation ids, in atlas micrometres."""
    from langslice.job.atlas import Atlas

    return Atlas(section.reach).reslice(section.slice_plane, "annotation")


def _times(mask: Image | None, kept: Image) -> Image:
    """*mask* times *kept* (0..1, read at *mask*'s pixels); *kept* alone for no *mask*."""
    if mask is None:
        return kept
    if mask.shape == kept.shape and np.allclose(mask.affine, kept.affine):
        on_mask = np.asarray(kept.array, np.float32)
    else:
        points = mask.index_to_physical(mask.index_grid())
        on_mask = np.asarray(kept.values_at(points, order=0, fill=1.0), np.float32)
    return mask.with_array(np.asarray(mask.array, np.float32) * on_mask)


def _moving_mask(value: object, section: Section, native: Image, *, damage: bool) -> Image | None:
    """A native plane array as an ``Image``, times 0 on the marked damage with *damage*."""
    from langslice.job.masks import damage_margin_um, damage_mask

    mask: Image | None
    if value is None or isinstance(value, Image):
        mask = value
    elif isinstance(value, np.ndarray) and value.shape[:2] == native.shape[:2]:
        mask = native.with_array(np.asarray(value, np.float32))
    else:
        raise RefusedError(
            f"moving_mask is a bool array on the native plane {native.shape[:2]} or an Image"
        )
    if not damage or not section.damaged_regions:
        return mask
    margin = damage_margin_um(section)
    kept = native.with_array((~damage_mask(section, margin_um=margin)).astype(np.float32))
    return _times(mask, kept)


@dataclass(frozen=True)
class FitTerms:
    """What ``register(..., terms=FitTerms(...))`` adds to a fit from the caller's tissue mask
    and landmarks, the same in every method (``landmarks`` in a method that takes them). No
    term is on by default, and no mask is ever made for the caller.

    *edge_pull* weighs an outline channel added to both images: the tissue mask on the fixed
    side, the atlas's brain (or *atlas_mask*) on the moving side, each blurred by
    *edge_sigma_um* and compared by mean squares, so the tissue's edge is pulled onto the
    atlas's from as far as the blur reaches. *ignore_atlas_beyond_um* leaves out, on both sides,
    what lies further than that from the tissue at the start: empty slide on the fixed side, and
    on the moving side the atlas there (lost tissue's atlas, which would otherwise pull the
    tissue's edge out over it). *lost_atlas_falloff_um* weighs, on the moving side, the atlas
    where the section has no tissue at the start by a Gaussian of its distance to the tissue
    (this sigma), so lost tissue's atlas counts less the further it lies from what is there,
    and the outline *edge_pull* pulls to draws in with it; a method with binary masks (Elastix) keeps the atlas weighed 0.5 or more, the atlas within
    1.18 sigmas. *landmarks* rows are ``[x, y, atlas_x, atlas_y]`` or with a
    weight after them: a fixed image grid pixel and the native atlas pixel it belongs at (the
    coordinates of ``native_xy`` and ``landmark_warp``), pulled together inside the fit."""

    tissue_mask: Mask = None
    edge_pull: float = 0.0
    edge_sigma_um: float = 100.0
    ignore_atlas_beyond_um: float | None = None
    lost_atlas_falloff_um: float | None = None
    atlas_mask: np.ndarray | None = None
    landmarks: npt.ArrayLike | None = None

    def __post_init__(self) -> None:
        _amount("edge_pull", self.edge_pull)
        _amount("edge_sigma_um", self.edge_sigma_um)
        if self.ignore_atlas_beyond_um is not None:
            _amount("ignore_atlas_beyond_um", self.ignore_atlas_beyond_um)
        if self.lost_atlas_falloff_um is not None:
            _amount("lost_atlas_falloff_um", self.lost_atlas_falloff_um, above_zero=True)


def _amount(name: str, value: object, *, above_zero: bool = False) -> None:
    """Refuse a :class:`FitTerms` number that is not finite, is negative, or is 0 where
    *above_zero*."""
    number = float(value) if isinstance(value, numbers.Real) else math.nan
    if not math.isfinite(number) or number < 0 or (above_zero and number == 0):
        bound = "more than 0" if above_zero else "0 or more"
        raise RefusedError(f"{name} is a finite number, {bound}; got {value!r}")


def _fit_terms(terms: object, held: Sequence[Section]) -> dict[str, FitTerms]:
    """Each section's :class:`FitTerms` by id: *terms* (None: no term) for every section, or a
    list of them (an entry None: no term) one per section in order; refused otherwise."""
    shown = "langslice.FitTerms(tissue_mask=..., edge_pull=3.0)"
    if terms is None or isinstance(terms, FitTerms):
        shared = FitTerms() if terms is None else terms
        return {section.id: shared for section in held}
    if not isinstance(terms, list | tuple):
        raise RefusedError(
            f"terms is a {shown}, or a list of them, one per section; not a {type(terms).__name__}"
        )
    entries = list(cast("list[object] | tuple[object, ...]", terms))
    if len(entries) != len(held):
        raise RefusedError(
            f"terms is one FitTerms per section: {len(held)} sections, {len(entries)} terms"
        )
    each: dict[str, FitTerms] = {}
    for section, entry in zip(held, entries, strict=True):
        if entry is not None and not isinstance(entry, FitTerms):
            raise RefusedError(
                f"terms for {section.id} is a {shown} or None, not a {type(entry).__name__}"
            )
        each[section.id] = FitTerms() if entry is None else entry
    return each


def _tissue(terms: FitTerms, section: Section) -> np.ndarray | None:
    """The tissue mask, bool on the fixed image grid; refused where a term needs one."""
    from langslice.job.masks import mask_weights

    needs = (
        terms.edge_pull > 0
        or terms.ignore_atlas_beyond_um is not None
        or terms.lost_atlas_falloff_um is not None
    )
    if terms.tissue_mask is None:
        if needs:
            raise RefusedError(
                "edge_pull, ignore_atlas_beyond_um and lost_atlas_falloff_um need tissue_mask: a "
                "bool array on the "
                "fixed image grid, the tissue you made"
            )
        return None
    if isinstance(terms.tissue_mask, Image):
        grid = _fixed_grid(section)
        points = grid.index_to_physical(grid.index_grid())
        held = terms.tissue_mask.values_at(points, order=0, fill=0.0)
        tissue = np.asarray(held, np.float32) >= 0.5
    else:
        tissue = mask_weights(terms.tissue_mask, section) >= 0.5
    if needs and not tissue.any():
        raise RefusedError(
            f"{section.id}: tissue_mask holds no tissue (no pixel at 0.5 or more); the edge "
            "pull, cutoff and falloff are measured from the tissue"
        )
    return tissue


def _fixed_grid(section: Section) -> Image:
    """The section's fixed image grid in its millimetres."""
    width, height = section.fixed_size
    step = section.spacing_mm
    return Image.grid((height, width), np.diag([step, step, 1.0]))


def _edge_images(
    *,
    fixed: Image,
    moving: Image,
    tissue: np.ndarray,
    native: Image,
    terms: FitTerms,
    section: Section,
    lost_weight: Image | None,
) -> tuple[Image, Image]:
    """*fixed* and *moving* with the outline channel last (:class:`FitTerms`); the atlas's
    brain in it times *lost_weight* (on the native plane), so the outline the tissue's edge is
    pulled to draws in with the falloff."""
    grid = _fixed_grid(section)
    if fixed.shape[:2] != grid.shape or not np.allclose(fixed.affine, grid.affine):
        raise RefusedError(f"edge_pull needs the fixed image on the fixed image grid {grid.shape}")
    if moving.shape[:2] != native.shape[:2] or not np.allclose(moving.affine, native.affine):
        raise RefusedError(
            f"edge_pull needs the moving image on the plane's native pixels {native.shape[:2]}"
        )
    brain = _brain(native, terms).astype(np.float32)
    if lost_weight is not None:
        brain *= np.asarray(lost_weight.array, np.float32)
    native_um = float(min(section.plane.px_um))
    sigma_um = float(terms.edge_sigma_um)
    tissue_edge = _blurred(tissue, sigma_um / 1000.0 / section.spacing_mm)
    atlas_edge = _blurred(brain, sigma_um / native_um)
    return (
        fixed.with_array(np.concatenate([channels(fixed), tissue_edge[..., None]], axis=-1)),
        moving.with_array(np.concatenate([channels(moving), atlas_edge[..., None]], axis=-1)),
    )


def _brain(native: Image, terms: FitTerms) -> np.ndarray:
    """The atlas's brain on the native plane, bool: *atlas_mask*, or every labelled pixel."""
    given = terms.atlas_mask
    if given is None:
        return np.asarray(native.array) > 0
    if given.shape[:2] != native.shape[:2]:
        raise RefusedError(f"atlas_mask is a bool array on the native plane {native.shape[:2]}")
    return np.asarray(given, np.float32) >= 0.5


def _falloff(
    tissue: np.ndarray, native: Image, initial: Transform, terms: FitTerms, section: Section
) -> Image:
    """The weight of each fixed grid pixel's atlas at the start, 0..1: where the atlas has brain
    and the section no tissue, a Gaussian of the distance to the tissue (sigma
    *lost_atlas_falloff_um*); 1 elsewhere."""
    falloff_um = float(terms.lost_atlas_falloff_um or 0.0)
    grid = _fixed_grid(section)
    brain = resampled(
        native.with_array(_brain(native, terms).astype(np.uint8)), initial, grid, order=0
    )
    lost = (np.asarray(brain) > 0) & ~tissue
    apart_px = cv2.distanceTransform((~tissue).astype(np.uint8), cv2.DIST_L2, 5)
    apart_um = np.asarray(apart_px, np.float32) * section.spacing_mm * 1000.0
    weight = np.where(lost, np.exp(-0.5 * (apart_um / falloff_um) ** 2), 1.0)
    return grid.with_array(weight.astype(np.float32))


def _blurred(mask: np.ndarray, sigma_px: float) -> np.ndarray:
    """*mask* as float32 under a Gaussian of *sigma_px* (none under half a pixel)."""
    values = np.ascontiguousarray(mask, dtype=np.float32)
    if sigma_px < 0.5:
        return values
    widest_px = float(max(values.shape[:2]))
    return np.asarray(cv2.GaussianBlur(values, (0, 0), min(sigma_px, widest_px)), dtype=np.float32)


def _near_tissue(tissue: np.ndarray, beyond_um: float, section: Section) -> Image:
    """The fixed image grid within *beyond_um* of the tissue, 0..1 as an ``Image``."""
    near = grown(tissue, beyond_um / (section.spacing_mm * 1000.0)) >= 0.5
    return _fixed_grid(section).with_array(near.astype(np.float32))


def _on_native(near: Image, initial: Transform, native: Image) -> Image:
    """*near* (on the fixed grid) read where *initial* takes each native atlas pixel back from,
    so on the fixed grid it is *near* again; 0 where a pixel comes from off the section."""
    points = native.index_to_physical(native.index_grid())
    back = np.asarray(initial.inverse().transform_points(points))
    held = near.values_at(back, order=0, fill=0.0)
    return native.with_array(np.nan_to_num(np.asarray(held, np.float32)))


def _landmarks(value: npt.ArrayLike, section: Section, native: Image) -> Landmarks:
    """Rows ``[x, y, atlas_x, atlas_y(, weight)]`` (:class:`FitTerms`) as ``Landmarks``."""
    rows = np.asarray(value, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] not in (4, 5) or not len(rows):
        raise RefusedError(
            "landmarks is one row per landmark: [x, y, atlas_x, atlas_y] or with a weight "
            f"after them (fixed image grid pixel, native atlas pixel); got shape {rows.shape}"
        )
    weights = rows[:, 4] if rows.shape[1] == 5 else np.ones(len(rows))
    try:
        return Landmarks(
            rows[:, :2] * section.spacing_mm, native.index_to_physical(rows[:, 2:4]), weights
        )
    except ValueError as exc:
        raise RefusedError(f"landmarks: {exc}") from exc


def _result(answer: object, runtime_s: float) -> RegistrationResult | Transform | None:
    """A method's *answer* as a registration takes it, its *runtime_s* filled in; else None."""
    transform: object = getattr(answer, "transform", answer)
    if isinstance(answer, Transform) or not isinstance(transform, Transform):
        return answer if isinstance(answer, Transform) else None
    if not isinstance(answer, RegistrationResult):
        return None
    return answer if answer.runtime_s else dataclasses.replace(answer, runtime_s=runtime_s)


def _check_method(method: object) -> int:
    """The sections *method* fits together; refused for a class or no ``register``."""
    at_once: object = getattr(method, "parallel_fits", 1)
    registers = callable(getattr(method, "register", None))
    if registers and isinstance(at_once, int) and not isinstance(method, type):
        return at_once
    shown = repr(method) if isinstance(method, str | int | float) else type(method).__name__
    raise RefusedError(
        "method is an object with register(fixed, moving, ...) and optionally parallel_fits (an "
        "int), such as langslice.ElastixAffineRegistration() or "
        f"langslice.FireantsSyNRegistration(); got {method if isinstance(method, type) else shown}"
    )


@dataclass(frozen=True)
class _Given:
    """``register``'s arguments, the same for every section."""

    fixed: FixedGiven
    moving: MovingGiven
    initial_transform: InitialTransform
    fixed_mask: Mask
    moving_mask: Mask
    metric: Metric | Sequence[Metric] | None
    weights: tuple[float, ...] | None
    damage: bool
    terms: dict[str, FitTerms]


@dataclass(frozen=True)
class _Inputs:
    """One section's registration inputs, as a method's ``register`` takes them."""

    fixed: Image
    moving: Image
    initial_transform: Transform
    fixed_mask: Image | None
    moving_mask: Image | None
    metric: Metric | Sequence[Metric] | None
    weights: tuple[float, ...] | None
    landmarks: Landmarks | None


def _inputs(section: Section, given: _Given) -> _Inputs:
    """*section*'s inputs: images, start and masks, with its :class:`FitTerms` added."""
    terms = given.terms[section.id]
    fixed = fixed_image_from(given.fixed, section)
    moving = moving_image_from(given.moving, section, section.slice_plane)
    initial = _initial(given.initial_transform, section)
    native = _native(section)
    fixed_mask = _fixed_mask(given.fixed_mask, section)
    moving_mask = _moving_mask(given.moving_mask, section, native, damage=given.damage)
    metric, weights = given.metric, given.weights
    tissue = _tissue(terms, section)
    lost_weight = None
    if tissue is not None and terms.lost_atlas_falloff_um is not None:
        weight = _falloff(tissue, native, initial, terms, section)
        lost_weight = _on_native(weight, initial, native)
        moving_mask = _times(moving_mask, lost_weight)
    if tissue is not None and terms.edge_pull > 0:
        count = channels(fixed).shape[-1]
        metric = (*per_channel(given.metric, count), "mean_squares")
        weights = (*(given.weights or (1.0,) * count), float(terms.edge_pull))
        fixed, moving = _edge_images(
            fixed=fixed,
            moving=moving,
            tissue=tissue,
            native=native,
            terms=terms,
            section=section,
            lost_weight=lost_weight,
        )
    if tissue is not None and terms.ignore_atlas_beyond_um is not None:
        near = _near_tissue(tissue, float(terms.ignore_atlas_beyond_um), section)
        fixed_mask = _times(fixed_mask, near)
        moving_mask = _times(moving_mask, _on_native(near, initial, native))
    landmarks = None if terms.landmarks is None else _landmarks(terms.landmarks, section, native)
    return _Inputs(fixed, moving, initial, fixed_mask, moving_mask, metric, weights, landmarks)


@plain_numbers
def register(
    sections: Section | Sequence[Section],
    method: RegistrationMethod,
    *,
    fixed: FixedGiven = "preprocessed",
    moving: MovingGiven = "nissl",
    initial_transform: InitialTransform = None,
    fixed_mask: Mask = None,
    moving_mask: Mask = None,
    metric: Metric | Sequence[Metric] | None = None,
    weights: Sequence[float] | None = None,
    damage: bool = True,
    terms: FitTerms | Sequence[FitTerms | None] | None = None,
) -> Registrations:
    """Register each section (one or a list) at its own plane with *method* (any object with
    ``register(fixed, moving, ...)``), as registrations not written; every argument but *terms*
    holds for every section, and marked damage stays out of the moving side unless
    ``damage=False``. *terms* adds an edge pull, a cutoff for atlas far from the tissue and
    landmarks (:class:`FitTerms`): one for every section, or a list of them, one per section in
    order, so sections with tissue masks of their own still fit together in one call. A
    section whose inputs, fit or result fail is in ``.failed`` saying why; the call says its
    estimated cost first. The arguments are in ``ENGINES.md``.
    """
    at_once = _check_method(method)
    held = sections_of(sections)
    name = type(method).__name__
    given = _Given(
        fixed,
        moving,
        initial_transform,
        fixed_mask,
        moving_mask,
        metric,
        None if weights is None else tuple(weights),
        damage,
        _fit_terms(terms, held),
    )

    def fitted(section: Section, using: RegistrationMethod) -> Registration:
        reach = section.reach
        digest = digest_now(reach, reach.record(section.id))
        label = f"{section.id}: the {type(using).__name__} of {section.id}"
        try:
            made = _inputs(section, given)
        except INPUT_FAILURES as exc:
            raise RefusedError(
                f"{section.id}: the registration's inputs could not be made "
                f"({type(exc).__name__}: {exc}); check that fixed, moving and the masks are "
                "images this section and the atlas have, one size per side"
            ) from exc
        extra = {} if made.landmarks is None else {"landmarks": made.landmarks}
        begun = time.perf_counter()
        try:
            result: object = using.register(
                made.fixed,
                made.moving,
                initial_transform=made.initial_transform,
                fixed_mask=made.fixed_mask,
                moving_mask=made.moving_mask,
                metric=made.metric,
                weights=made.weights,
                **extra,
            )
        except FIT_FAILURES as exc:
            raise RefusedError(f"{label} failed: {_failure(exc)}") from exc
        unstored = (
            f"{label}'s result did not become a registration ({{}}); a method returns a "
            "RegistrationResult whose transform maps the section's millimetres to the atlas's "
            "micrometres"
        )
        stored = _result(result, time.perf_counter() - begun)
        if stored is None:
            held = type(getattr(result, "transform", result)).__name__
            raise RefusedError(unstored.format(f"its transform is a {held}"))
        try:
            return section.registration_from(stored, digest=digest, settings=repr(using))
        except ValueError as exc:
            raise RefusedError(unstored.format(f"{type(exc).__name__}: {exc}")) from exc

    found = None
    if estimates.switched_on():
        try:
            pixels = int(np.prod(fixed_image_from(fixed, held[0]).shape[:2]))
        except (RefusedError, *INPUT_FAILURES):
            pixels = 0
        found = estimates.estimate(
            name,
            method,
            lambda short: fitted(held[0], short),
            pixels=pixels,
            fits=len(held),
            at_once=at_once,
            on_gpu=fits_on_gpu(),
        )
    if found is not None:
        tell(found.said())
    return fit_each(
        held,
        lambda section: fitted(section, method),
        at_once=at_once,
        engine=name,
        facts=None if found is None else found.facts(),
    )
