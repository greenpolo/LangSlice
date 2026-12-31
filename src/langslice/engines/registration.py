"""``langslice.register``: the registration stages in order, over sections.

Each stage is a public call that works alone; :func:`register` only orders them for each
section at each plane.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    Preprocess,
    RegistrationInputs,
    RegistrationMethod,
    RegistrationResult,
)
from langslice.core.geometry.transforms import AffineTransform, CompositeTransform, Transform
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import estimates
from langslice.engines.blocks import atlas_of
from langslice.engines.candidates import fit_each, sections_of, tell
from langslice.engines.estimates import FitEstimate
from langslice.job.given_images import (
    fixed_image_from,
    moving_image_from,
    moving_on_plane,
    picked,
)
from langslice.job.registration import digest_now

if TYPE_CHECKING:
    from langslice.job.registration import Registration, Registrations
    from langslice.job.section import Section


INPUT_FAILURES: tuple[type[Exception], ...] = (OSError, ValueError)
"""What making a section's fixed and moving images and masks raises when the files or the
arrays given cannot be read as them."""

FIT_FAILURES: tuple[type[Exception], ...] = (
    MemoryError,
    OSError,
    RuntimeError,
    ValueError,
    cv2.error,
)
"""What a preprocessing step or a method raises when its fit fails (LangSlice's own raise these:
an engine's error, a GPU out of memory, inputs the method cannot take); any other exception is a
bug and is raised as it is."""

FAILURE_CHARS = 240
"""The most characters of an engine error's first line a refusal repeats."""


def _failure(exc: BaseException) -> str:
    """What a refusal says of a fit that failed with *exc*: its error's first line (at most
    :data:`FAILURE_CHARS` characters); a GPU out of memory is said in words: another fit held it,
    and the call can run again."""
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


def _after(outer: Transform, inner: Transform) -> Transform:
    """*outer* after *inner*, an affine where they meet multiplied into one, so a method's own
    step stays the first of the whole (a taper weighs it)."""
    if isinstance(outer, CompositeTransform) and isinstance(outer.transforms[0], AffineTransform):
        rest = outer.transforms[1:]
        met = outer.transforms[0] @ inner
        return CompositeTransform(rest) @ met if rest else met
    return outer @ inner


def _single(metric: Any) -> bool:
    """Whether *metric* is one metric (or None) rather than one per channel."""
    return metric is None or isinstance(metric, str) or callable(metric)


def _metrics(single: Any, inputs: RegistrationInputs) -> Any:
    """The metric a method is called with: *single* where the inputs leave it to the method."""
    if inputs.metric is None:
        return single
    return tuple(single if one is None else one for one in inputs.metric)


def _initial(value: Any, section: Section, plane: SlicePlane) -> Transform:
    if value is None:
        return section.transform(plane)
    if isinstance(value, Transform):
        return value
    if isinstance(value, str) and value == "current":
        return section.transform(deformation=True)
    return section.transform(plane, initial_transform=value)


def _fixed_mask(value: Any, section: Section) -> Any:
    """A section mask as its weights on the fixed image grid; an ``Image`` or None as it is."""
    from langslice.job.masks import as_section_mask

    if value is None or isinstance(value, Image):
        return value
    return np.asarray(as_section_mask(value, section).weights, dtype=np.float32)


def _moving_mask(value: Any, section: Section, plane: SlicePlane) -> Any:
    """An ``AtlasMask`` as its pixels on the native plane at *plane*; else as it is."""
    from langslice.job.masks import AtlasMask

    if value is None or isinstance(value, (Image, np.ndarray)):
        return value
    if not isinstance(value, AtlasMask):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "moving_mask is an AtlasMask, a bool array on the native plane or an Image",
        )
    run = section.reach.run
    return value.on(section, plane.on(run.workspace.atlas, run.state.plane))


def _damage_left_out(given: Any, section: Section, plane: SlicePlane, moving: Image) -> Any:
    """*given* (the moving mask as :func:`_moving_mask` made it) times 0 on the section's marked
    damage widened by its margin (as ``damage_zone``, worked out at *plane*), on *moving*'s grid
    or *given*'s own; *given* while nothing is marked."""
    from langslice.job.masks import AtlasMask, damage_margin_um

    if not section.damaged_regions:
        return given
    run = section.reach.run
    margin_um = damage_margin_um(section)
    planes = plane.on(run.workspace.atlas, run.state.plane)
    zone = AtlasMask.damage(section).dilate(margin_um).on(section, planes)
    kept = atlas_of(section).reslice(plane, "annotation").with_array((~zone).astype(np.float32))
    if isinstance(given, Image):
        weights = np.asarray(given.array, np.float32) * _read_on(kept, given)
        return given.with_array(weights)
    on_moving = _read_on(kept, moving)
    return on_moving if given is None else np.asarray(given, np.float32) * on_moving


def _read_on(mask: Image, grid: Image) -> np.ndarray:
    """*mask*'s values at *grid*'s pixels (nearest, 1 off the mask), ``(rows, cols)``."""
    if mask.shape == grid.shape and np.allclose(mask.affine, grid.affine):
        return np.asarray(mask.array, np.float32)
    points = grid.index_to_physical(grid.index_grid())
    return np.asarray(mask.values_at(points, order=0, fill=1.0), np.float32)


def plane_of(registration: Registration) -> SlicePlane:
    """The plane a registration is held at (its candidate plane), else its section's own."""
    own = registration.section.slice_plane
    position = own.position_mm if registration.plane_mm is None else float(registration.plane_mm)
    angles = own.angles if registration.at_angles is None else registration.at_angles
    return SlicePlane(position, float(angles[0]), float(angles[1]))


def matched_fraction(
    *, fixed: Any = "preprocessed", moving: Any = "nissl", damage: bool = True
) -> Callable[[Registration], float]:
    """A score of registrations, to rank a section's candidates (``max(found, key=score)``):
    the share of the section image *fixed*'s variance that the atlas image *moving*,
    read under the registration at its plane and mapped into the section's
    intensities by a gain and an offset per channel (least squares), explains,
    over every fixed image grid pixel: 1 is a perfect match, 0 none. *fixed*
    and *moving* are what :func:`register` takes for them (a name, an image or
    an array of your own), or a dict of them by section id or a callable
    ``f(section, plane)``; a moving ``Image`` is resampled onto the plane's native pixels.
    *damage* leaves out the pixels the registration lays on the section's marked damage and its
    margin, as :func:`register` does."""

    def score(registration: Registration) -> float:
        section = registration.section
        plane = plane_of(registration)
        native = moving_on_plane(picked(moving, section, plane), section, plane)
        under = native.values(registration.map).reshape(-1, 1 if native.array.ndim == 2 else -1)
        width, height = section.fixed_size
        step = section.spacing_mm
        rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
        points = np.stack([cols * step, rows * step], -1)
        image = fixed_image_from(picked(fixed, section, plane), section)
        seen = image.values_at(points).reshape(height * width, -1)
        if damage and section.damaged_regions:
            kept = _damage_left_out(None, section, plane, native)
            compared = native.with_array(kept).values(registration.map, order=0, fill=1.0) >= 0.5
            seen, under = seen[compared.reshape(-1)], under[compared.reshape(-1)]
        return explained_variance(seen, under)

    return score


def explained_variance(fixed: np.ndarray, moving: np.ndarray) -> float:
    """``1 - SSE / SST`` of *fixed* ``(n, C)`` fitted by ``[1, moving]`` per channel."""
    basis = np.concatenate([np.ones((len(moving), 1)), moving], 1)
    coefficients, *_ = np.linalg.lstsq(basis, fixed, rcond=None)
    residual = fixed - basis @ coefficients
    total = float(np.sum((fixed - fixed.mean(0)) ** 2))
    return 1.0 - float(np.sum(residual**2)) / total if total > 0 else 0.0


@plain_numbers
def register(
    sections: Any,
    method: RegistrationMethod | Any,
    *,
    fixed: Any = "preprocessed",
    moving: Any = "nissl",
    preprocess: Sequence[Preprocess] = (),
    initial_transform: Any = None,
    fixed_mask: Any = None,
    moving_mask: Any = None,
    metric: Any = None,
    regularizer: Any = None,
    weights: Sequence[float] | None = None,
    taper: Any = None,
    at: SlicePlane | Mapping[str, SlicePlane] | None = None,
    at_once: int | None = None,
    damage: bool = True,
) -> Registrations:
    """Register each section (a ``Section`` or a list of them) with *method*, as registrations
    not written. Every argument holds for every section; a setting of one section's own is a
    call of its own.

    - *method*: any object with ``register(fixed, moving, ...)``, a solver of your own included.
    - *fixed*: a section image's name, a list of names (stacked as channels), an ``Image`` or a
      fixed image grid array (channels last for several).
    - *moving*: an atlas image's name, ``annotation``, a volume on the atlas grid (each through
      ``job.atlas.reslice(plane, image=...)``), an array on the plane's native pixels (that
      reslice's shape, channels last for several) or an ``Image``.
    - *preprocess*: callables of a
      :class:`~langslice.core.geometry.registration.RegistrationInputs` returning one, run in
      order; none by default (:mod:`langslice.engines.stain` holds ``ResampleToSpacing`` and
      ``EdgeChannel``).
    - *initial_transform*: None (the section's placement at the plane), a ``Transform``, a
      registration holding a transform, a fixed image grid-to-native matrix, or ``"current"``
      (placement and deformation, which ``ResampleToSpacing`` reads exactly).
    - *fixed_mask*: a ``SectionMask``, a fixed image grid array or an ``Image``; *moving_mask*:
      an ``AtlasMask``, a native-plane array or an ``Image``. No mask by default.
    - *damage*: the section's marked damage (``mark_damage``), widened by
      ``damage_margin_um(section)`` and worked out at the section's plane, is left out of the
      moving side: the method's moving mask is *moving_mask* (every pixel without one) times 0
      there. False compares the marked regions too.
    - *metric*, *regularizer*, *weights*: as the method takes them, *weights* and a *metric*
      given as a sequence one entry per channel; a channel a preprocessing step adds carries its
      own.
    - *taper*: weighs a deformation the method added (``SectionMask.taper``). A restricted fit:
      ``fixed_mask=SectionMask.from_regions(s, r).dilate(300)``,
      ``moving_mask=AtlasMask.from_regions(r).dilate(300)``,
      ``taper=SectionMask.from_regions(s, r).dilate(300).taper(300)``.
    - *at*: the plane to fit at, a ``SlicePlane`` for every section or ``{section id:
      SlicePlane}``; None (and a section the dict leaves out) fits at the section's own. A
      registration at another plane holds it (``at_position_mm``, ``at_angles``); trying several
      planes is a loop of calls.
    - *at_once*: fits run together on threads (the method's ``parallel_fits``, else one).

    A failed section is in ``.failed`` with its refusal: ``BAD_ARGUMENT`` when its inputs
    cannot be made, ``FIT_FAILED`` when a step or the method fails, or its result cannot be stored.
    An exception a step or the method raises that is not a fit's failure (a bug in a method of
    your own) is raised as it is.
    """
    _check_method(method)
    call = _Call(
        method=method,
        fixed=fixed,
        moving=moving,
        preprocess=tuple(preprocess),
        initial_transform=initial_transform,
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
        metric=metric,
        regularizer=regularizer,
        weights=weights,
        taper=taper,
        damage=damage,
        at=at,
    )
    together = int(getattr(method, "parallel_fits", 1) if at_once is None else at_once)
    ahead = _ahead(call, sections, together) if estimates.switched_on() else None
    if ahead is not None and ahead.estimate is not None:
        tell(estimates.said(ahead.estimate))
    begun = time.monotonic()
    facts = None if ahead is None or ahead.estimate is None else ahead.estimate.facts()
    made = fit_each(sections, call.fit, at_once=together, engine=call.name, facts=facts)
    if ahead is not None and made and not made.failed:
        elapsed = time.monotonic() - begun
        estimates.observe(ahead.plan, elapsed)
        if ahead.estimate is not None and ahead.plan.fits > 1:
            tell(
                f"[{call.name}] took {estimates.duration(elapsed)}; "
                f"estimated {estimates.duration(ahead.estimate.call_s)}"
            )
    return made


def estimate(
    sections: Any,
    method: RegistrationMethod | Any,
    *,
    fixed: Any = "preprocessed",
    moving: Any = "nissl",
    preprocess: Sequence[Preprocess] = (),
    initial_transform: Any = None,
    fixed_mask: Any = None,
    moving_mask: Any = None,
    metric: Any = None,
    regularizer: Any = None,
    weights: Sequence[float] | None = None,
    taper: Any = None,
    at: SlicePlane | Mapping[str, SlicePlane] | None = None,
    at_once: int | None = None,
    fresh: bool = False,
    damage: bool = True,
) -> FitEstimate | None:
    """What :func:`register` with these arguments would cost on this computer, before it runs:
    the time of one fit and of the call, and the RAM and GPU memory a fit adds.

    It runs the method on the first section with its iterations cut short (about 8% of a
    fit), or reads an earlier trial of the same method and settings on this computer
    (:mod:`langslice.engines.estimates`); *fresh* runs a new trial. :func:`register` does the
    same before every call and says the estimate on standard error, with a warning when the
    call is estimated at more than an hour or a fit needs more RAM than is free. None when the
    method has no ``iterations`` to cut and no earlier trial of it is kept, or the first
    section's inputs cannot be made.
    """
    _check_method(method)
    call = _Call(
        method=method,
        fixed=fixed,
        moving=moving,
        preprocess=tuple(preprocess),
        initial_transform=initial_transform,
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
        metric=metric,
        regularizer=regularizer,
        weights=weights,
        taper=taper,
        damage=damage,
        at=at,
    )
    together = int(getattr(method, "parallel_fits", 1) if at_once is None else at_once)
    ahead = _ahead(call, sections, together, fresh=fresh)
    return None if ahead is None else ahead.estimate


def _check_method(method: Any) -> None:
    """Refuse a *method* no fit could run, before any fit does (``BAD_ARGUMENT``): one with no
    ``register``, or a method's class handed over in place of an instance of it."""
    if isinstance(method, type):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"method is an instance such as {method.__name__}(); {method.__name__} is the class",
        )
    if callable(getattr(method, "register", None)):
        return
    shown = repr(method) if isinstance(method, (str, int, float)) else type(method).__name__
    raise RefusedError(
        RefusalCode.BAD_ARGUMENT,
        "method is an object with register(fixed, moving, ...), such as "
        "langslice.ElastixAffineRegistration() or langslice.FireantsSyNRegistration(); "
        f"got {shown}",
    )


@dataclass(frozen=True)
class _Ahead:
    """A call's plan for its estimate, and the estimate (None when nothing measured it)."""

    plan: estimates.Planned
    estimate: FitEstimate | None


def _ahead(call: _Call, sections: Any, together: int, *, fresh: bool = False) -> _Ahead | None:
    """The estimate of *call* over *sections*, from the first one; None when its inputs cannot
    be made."""
    work = sections_of(sections)
    section = work[0]
    try:
        shape = fixed_image_from(call.fixed, section).shape
    except (RefusedError, *INPUT_FAILURES):
        return None
    plan = estimates.planned(
        call.name, call.method, pixels=int(np.prod(shape[:2])), fits=len(work), at_once=together
    )

    def run(short: Any) -> object:
        return call.registered(section, short)

    try:
        return _Ahead(plan, estimates.estimated(plan, call.method, run, fresh=fresh))
    except RefusedError:
        return _Ahead(plan, None)


@dataclass(frozen=True)
class _Call:
    """One :func:`register` call's arguments, and a section's fit from them."""

    method: Any
    fixed: Any
    moving: Any
    preprocess: tuple[Preprocess, ...]
    initial_transform: Any
    fixed_mask: Any
    moving_mask: Any
    metric: Any
    regularizer: Any
    weights: Sequence[float] | None
    taper: Any
    damage: bool
    at: SlicePlane | Mapping[str, SlicePlane] | None

    @property
    def name(self) -> str:
        return str(getattr(self.method, "__name__", type(self.method).__name__))

    def plane(self, section: Section) -> tuple[SlicePlane, SlicePlane | None]:
        """The plane the section is fitted at, and it again when it is not the section's own."""
        given = self.at.get(section.id) if isinstance(self.at, Mapping) else self.at
        if given is None:
            return section.slice_plane, None
        if not isinstance(given, SlicePlane):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "at is a SlicePlane, or a dict of them by section id "
                f"(langslice.SlicePlane(position_mm, pitch_deg, yaw_deg)); got {given!r}",
            )
        return given, given

    def fit(self, section: Section) -> Registration:
        return self.registered(section)

    def registered(self, section: Section, fitting: Any = None) -> Registration:
        """The section's registration at its plane, by *fitting* (default: the call's method)."""
        plane, explicit = self.plane(section)
        reach = section.reach
        digest = digest_now(reach, reach.records.get(section.id))
        fitting = self.method if fitting is None else fitting
        label = f"{type(fitting).__name__} of {section.id}"
        try:
            moving_image = moving_image_from(self.moving, section, plane)
            moving_mask = _moving_mask(self.moving_mask, section, plane)
            if self.damage:
                moving_mask = _damage_left_out(moving_mask, section, plane, moving_image)
            inputs = RegistrationInputs(
                fixed=fixed_image_from(self.fixed, section),
                moving=moving_image,
                initial_transform=_initial(self.initial_transform, section, plane),
                fixed_mask=_fixed_mask(self.fixed_mask, section),
                moving_mask=moving_mask,
                labels=atlas_of(section).reslice(plane, "annotation") if self.preprocess else None,
                weights=None if self.weights is None else tuple(self.weights),
                metric=None if _single(self.metric) else tuple(self.metric),
            )
        except INPUT_FAILURES as exc:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{section.id}: the registration's inputs could not be made "
                f"({type(exc).__name__}: {exc}); check that fixed, moving and the masks are "
                "images this section and the atlas have, one size per side",
            ) from exc
        try:
            for step in self.preprocess:
                inputs = step(inputs)
            result = fitting.register(
                inputs.fixed,
                inputs.moving,
                initial_transform=inputs.initial_transform,
                fixed_mask=inputs.fixed_mask,
                moving_mask=inputs.moving_mask,
                metric=_metrics(self.metric if _single(self.metric) else None, inputs),
                regularizer=self.regularizer,
                weights=inputs.weights,
            )
        except FIT_FAILURES as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED, message=f"{section.id}: the {label} failed: {_failure(exc)}"
            ) from exc
        transform = result.transform if isinstance(result, RegistrationResult) else result
        if not isinstance(transform, Transform):
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"{section.id}: the {label}'s result did not become a registration (its transform "
                f"is a {type(transform).__name__}); a method returns a RegistrationResult whose "
                "transform maps the section's millimetres to the atlas's micrometres",
            )
        if inputs.moving_initial_transform is not None:
            whole = _after(inputs.moving_initial_transform, transform)
            result = (
                replace(result, transform=whole)
                if isinstance(result, RegistrationResult)
                else whole
            )
        try:
            return section.registration_from(result, explicit, digest=digest, taper=self.taper)
        except ValueError as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"{section.id}: the {label}'s result did not become a registration "
                f"({type(exc).__name__}: {exc}); a method returns a RegistrationResult whose "
                "transform maps the section's millimetres to the atlas's micrometres",
            ) from exc
