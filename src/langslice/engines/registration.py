"""``langslice.register``: the registration stages in order, over sections.

Each stage is a public call that works alone; :func:`register` only orders them for each
section at each plane.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import SlicePlane
from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    Preprocess,
    RegistrationInputs,
    RegistrationMethod,
)
from langslice.core.geometry.transforms import AffineTransform, CompositeTransform, Transform
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import estimates
from langslice.engines.blocks import atlas_of
from langslice.engines.candidates import fit_each, for_section, sections_of, tell
from langslice.engines.channels import Channel, channels_of, named
from langslice.engines.engine_log import engine_output, failure_message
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


def _with_channels(
    fixed: Image, moving: Image, channels: Sequence[Channel], section: Section, plane: SlicePlane
) -> tuple[Image, Image]:
    """*fixed* and *moving* with each of *channels* stacked on as a further channel, each side
    made as *fixed* and *moving* are (``BAD_ARGUMENT`` for a side of more than one channel)."""
    fixed_layers, moving_layers = [fixed.array], [moving.array]
    for channel in channels:
        on_section = fixed_image_from(picked(channel.section_image, section, plane), section)
        on_atlas = moving_image_from(picked(channel.atlas_image, section, plane), section, plane)
        for side, image in (("section_image", on_section), ("atlas_image", on_atlas)):
            if np.asarray(image.array).ndim != 2:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"a channel's {side} is one 2-D image; got shape "
                    f"{np.asarray(image.array).shape}: give each layer as a channel of its own",
                )
        fixed_layers.append(on_section.array)
        moving_layers.append(on_atlas.array)
    stack_fixed = np.stack([np.asarray(layer, np.float32) for layer in fixed_layers], axis=-1)
    stack_moving = np.stack([np.asarray(layer, np.float32) for layer in moving_layers], axis=-1)
    return fixed.with_array(stack_fixed), moving.with_array(stack_moving)


def _after(outer: Transform, inner: Transform) -> Transform:
    """*outer* after *inner*, an affine where they meet multiplied into one, so a method's own
    step stays the first of the whole (a taper weighs it)."""
    if isinstance(outer, CompositeTransform) and isinstance(outer.transforms[0], AffineTransform):
        rest = outer.transforms[1:]
        met = outer.transforms[0] @ inner
        return CompositeTransform(rest) @ met if rest else met
    return outer @ inner


def _single(metric: Any) -> bool:
    """Whether *metric* is one metric (or None) rather than one per pair."""
    return metric is None or isinstance(metric, str) or callable(metric)


def _per_pair(given: Any, pairs: int, name: str) -> tuple[Any, ...]:
    """*given* as one entry per pair of images (``BAD_ARGUMENT`` for another count)."""
    held = tuple(given)
    if len(held) != pairs:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{name} has {len(held)} entries for {pairs} pairs of images: one for the "
            "first pair and one for each of channels=; a channel a preprocessing step "
            "adds carries its own (EdgeChannel's weight, the first pair's metric)",
        )
    return held


def _pair_weights(given: Any, channels: Sequence[Channel]) -> tuple[Any, ...] | None:
    """The weights of every pair: *given*, else each channel's own after 1 for the first pair."""
    if given is not None:
        return _per_pair(given, 1 + len(channels), "weights")
    if channels:
        return (1.0, *(channel.weight for channel in channels))
    return None


def _pair_metrics(given: Any, channels: Sequence[Channel]) -> tuple[Any, ...] | None:
    """The metric of every pair when they differ: *given* as a sequence, else each channel's own
    after the first pair's; None when one metric serves all."""
    if not _single(given):
        return _per_pair(given, 1 + len(channels), "metric")
    if channels:
        return (None, *(channel.metric for channel in channels))
    return None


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


def _damage_left_out(
    given: Any, section: Section, plane: SlicePlane, moving: Image
) -> tuple[Any, dict[str, Any] | None]:
    """*given* (the moving mask as :func:`_moving_mask` made it) times 0 on the section's marked
    damage widened by its margin (as ``damage_zone``, worked out at *plane*), on *moving*'s grid
    or *given*'s own, and what was left out (the regions and the margin); *given* and None while
    nothing is marked."""
    from langslice.job.masks import AtlasMask, damage_margin_um

    if not section.damaged_regions:
        return given, None
    run = section.reach.run
    margin_um = damage_margin_um(section)
    planes = plane.on(run.workspace.atlas, run.state.plane)
    zone = AtlasMask.damage(section).dilate(margin_um).on(section, planes)
    kept = atlas_of(section).reslice(plane, "annotation").with_array((~zone).astype(np.float32))
    left_out = {"regions": list(section.damaged_regions), "margin_mm": margin_um / 1000.0}
    if isinstance(given, Image):
        weights = np.asarray(given.array, np.float32) * _read_on(kept, given)
        return given.with_array(weights), left_out
    on_moving = _read_on(kept, moving)
    return (on_moving if given is None else np.asarray(given, np.float32) * on_moving), left_out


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
    an array of your own, a dict by section id or a callable); a moving
    ``Image`` is resampled onto the plane's native pixels. *damage* leaves out the pixels the
    registration lays on the section's marked damage and its margin, as :func:`register` does."""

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
            kept, _ = _damage_left_out(None, section, plane, native)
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
    channels: Any = None,
    taper: Any = None,
    at: SlicePlane | Mapping[str, SlicePlane] | None = None,
    at_once: int | None = None,
    damage: bool = True,
) -> Registrations:
    """Register each section (a ``Section`` or a list of them) with *method*, as registrations
    not written.

    Every argument but *sections*, *preprocess*, *channels*, *at* and *at_once* also takes a dict
    ``{section id: value}``, or a callable ``f(section, plane)`` called once per section (each of
    a channel's images does too).

    - *method*: any object with ``register(fixed, moving, ...)``, a solver of your own included.
      A callable suits a method that keeps state per fit or holds a section's own landmarks.
    - *fixed*: a section image's name, a list of names (stacked as channels), an ``Image`` or a
      fixed image grid array.
    - *moving*: an atlas image's name, ``annotation``, a volume on the atlas grid (each through
      ``job.atlas.reslice(plane, image=...)``), an array on the plane's native pixels (that
      reslice's shape) or an ``Image``.
    - *channels*: further ``(section_image, atlas_image[, weight])`` pairs, or dicts with
      ``metric`` and ``normalize`` too (:mod:`langslice.engines.channels`); the section image
      takes what *fixed* takes and the atlas image what *moving* takes, one image a side, each
      also a dict of section ids or a callable ``f(section, plane)``.
    - *preprocess*: callables of a
      :class:`~langslice.core.geometry.registration.RegistrationInputs` returning one, run in
      order; none by default (``StainPreprocessing()`` is LangSlice's stain-fit chain).
    - *initial_transform*: None (the section's placement at the plane), a ``Transform``, a
      registration holding a transform, a fixed image grid-to-native matrix, or ``"current"``
      (placement and deformation, which ``ResampleToSpacing`` reads exactly).
    - *fixed_mask*: a ``SectionMask``, a fixed image grid array or an ``Image``; *moving_mask*:
      an ``AtlasMask``, a native-plane array or an ``Image``. No mask by default.
    - *damage*: the section's marked damage (``mark_damage``), widened by
      ``damage_margin_um(section)`` and worked out at the section's plane, is left out of the
      moving side: the method's moving mask is *moving_mask* (every pixel without one) times 0
      there. The registration's record says what was left out (``damage_left_out``). False
      compares the marked regions too.
    - *metric*, *regularizer*, *weights*: as the method takes them. *weights*, and a *metric*
      given as a sequence, hold one entry for the first pair and one per channel
      (``BAD_ARGUMENT`` otherwise); a channel a preprocessing step adds carries its own.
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
        channels=channels_of(channels),
        taper=taper,
        damage=damage,
        at=at,
    )
    together = int(getattr(method, "parallel_fits", 1) if at_once is None else at_once)
    ahead = _ahead(call, sections, together) if estimates.switched_on() else None
    if ahead is not None and ahead.estimate is not None:
        tell(ahead.estimate.words())
        estimates.checked(ahead.estimate)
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
    channels: Any = None,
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
    same before every call, says the estimate on standard error and refuses a call estimated
    at more than an hour, or a fit needing more RAM than is free, unless it runs inside
    ``with langslice.engines.allow_long_fits():``. None when the method has no ``iterations``
    to cut and no earlier trial of it is kept, or the first section's inputs cannot be made.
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
        channels=channels_of(channels),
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
    for one in method.values() if isinstance(method, dict) else (method,):
        if isinstance(one, type):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"method is an instance such as {one.__name__}(); {one.__name__} is the class",
            )
        if callable(getattr(one, "register", None)) or callable(one):
            continue
        shown = repr(one) if isinstance(one, (str, int, float)) else type(one).__name__
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "method is an object with register(fixed, moving, ...), such as "
            "langslice.ElastixAffineRegistration() or langslice.FireantsSyNRegistration(), "
            "a dict of them by section id, or a callable f(section, plane) returning one; "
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
    plane, _ = call.plane(section)
    try:
        fitting = picked(call.method, section, plane)
        shape = fixed_image_from(picked(call.fixed, section, plane), section).shape
    except (RefusedError, *ENGINE_FAILURES):
        return None
    plan = estimates.planned(
        call.name, fitting, pixels=int(np.prod(shape[:2])), fits=len(work), at_once=together
    )

    def run(short: Any) -> object:
        return call.registered(section, short)

    try:
        return _Ahead(plan, estimates.estimated(plan, fitting, run, fresh=fresh))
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
    channels: tuple[Channel, ...]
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
        """The section's registration at its plane, by *fitting* (default: the call's method
        for it)."""
        plane, explicit = self.plane(section)
        reach = section.reach
        digest = digest_now(reach, reach.records.get(section.id))
        log = reach.run.job.engine_log
        label = f"{self.name} of {section.id}"
        try:
            fitting = picked(self.method, section, plane) if fitting is None else fitting
            label = f"{type(fitting).__name__} of {section.id}"
            fixed_value = picked(self.fixed, section, plane)
            moving_value = picked(self.moving, section, plane)
            fixed_image = fixed_image_from(fixed_value, section)
            moving_image = moving_image_from(moving_value, section, plane)
            if self.channels:
                fixed_image, moving_image = _with_channels(
                    fixed_image, moving_image, self.channels, section, plane
                )
            moving_mask = _moving_mask(picked(self.moving_mask, section, plane), section, plane)
            left_out = None
            if self.damage:
                moving_mask, left_out = _damage_left_out(moving_mask, section, plane, moving_image)
            given_weights = for_section(self.weights, section)
            given_metric = for_section(self.metric, section)
            single = given_metric if _single(given_metric) else None
            inputs = RegistrationInputs(
                fixed=fixed_image,
                moving=moving_image,
                initial_transform=_initial(
                    picked(self.initial_transform, section, plane), section, plane
                ),
                fixed_mask=_fixed_mask(picked(self.fixed_mask, section, plane), section),
                moving_mask=moving_mask,
                labels=atlas_of(section).reslice(plane, "annotation") if self.preprocess else None,
                weights=_pair_weights(given_weights, self.channels),
                metric=_pair_metrics(given_metric, self.channels),
                keep_values=(False, *(not channel.normalize for channel in self.channels)),
            )
            taper_value = picked(self.taper, section, plane)
        except ENGINE_FAILURES as exc:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{section.id}: the registration's inputs could not be made "
                f"({type(exc).__name__}: {exc}); check that fixed, moving, channels= and "
                "the masks are images this section and the atlas have, one size per side",
            ) from exc
        try:
            with engine_output(log, label):
                for step in self.preprocess:
                    inputs = step(inputs)
                result = fitting.register(
                    inputs.fixed,
                    inputs.moving,
                    initial_transform=inputs.initial_transform,
                    fixed_mask=inputs.fixed_mask,
                    moving_mask=inputs.moving_mask,
                    metric=_metrics(single, inputs),
                    regularizer=for_section(self.regularizer, section),
                    weights=inputs.weights,
                )
                if inputs.moving_initial_transform is not None:
                    whole = _after(inputs.moving_initial_transform, result.transform)
                    result = replace(result, transform=whole)
        except ENGINE_FAILURES as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                message=f"{section.id}: "
                + failure_message(f"{type(exc).__name__}: {exc}", log, f"the {label} failed"),
            ) from exc
        try:
            return section.registration_from(
                result,
                explicit,
                digest=digest,
                taper=taper_value,
                note=" ".join([result.method, *inputs.report.get("warnings", [])])
                if inputs.report.get("warnings")
                else "",
                record={
                    **({"preprocess_report": inputs.report} if inputs.report else {}),
                    "fixed": named(fixed_value),
                    "moving": named(moving_value),
                    "channels": [channel.payload() for channel in self.channels],
                    "preprocess": [named(step) for step in self.preprocess],
                    "metric": named(given_metric),
                    "weights": None if inputs.weights is None else list(inputs.weights),
                    "masks": [self.fixed_mask is not None, self.moving_mask is not None],
                    "damage_left_out": left_out,
                    "position_mm": plane.position_mm,
                    "angles": list(plane.angles),
                },
            )
        except ENGINE_FAILURES as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"{section.id}: the {label}'s result did not become a registration "
                f"({type(exc).__name__}: {exc}); a method returns a RegistrationResult "
                "whose transform maps the section's millimetres to the atlas's micrometres",
            ) from exc
