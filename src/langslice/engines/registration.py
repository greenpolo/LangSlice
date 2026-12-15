"""``langslice.register``: the registration stages in order, over sections.

Each stage is a public call that works alone; :func:`register` only orders
them for each section at each plane:

1. the fixed image, ``section.image(name)`` (or the caller's ``Image``);
2. the moving image, ``job.atlas.reslice(plane, image=...)``;
3. the caller's preprocessing steps, in order (none by default; the
   steps of :mod:`langslice.engines._shared.stain` are LangSlice's);
4. ``method.register(fixed, moving, ...)``, a
   :class:`~langslice.core.geometry.registration.RegistrationResult`;
5. ``section.proposal_from(result, plane)``, a proposal not written
   (``job.write`` writes what the caller keeps).

Nothing is masked, stretched or filtered unless the caller says so.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import SlicePlane
from langslice.core.failures import ENGINE_FAILURES
from langslice.core.fits.engine_log import engine_output, failure_message
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    Preprocess,
    RegistrationInputs,
    RegistrationMethod,
)
from langslice.core.geometry.transforms import Transform
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._shared.candidates import candidate_planes, fit_each, for_section
from langslice.engines._shared.channels import Channel, channels_of
from langslice.library.proposal import digest_now

if TYPE_CHECKING:
    from langslice.library.atlas import Atlas
    from langslice.library.proposal import Proposal
    from langslice.library.proposals import Proposals
    from langslice.library.section import Section


def _named(value: Any) -> Any:
    """What a record keeps of a slot: a name as it is, else its type or callable's name."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_named(item) for item in value]
    return str(getattr(value, "__name__", type(value).__name__))


def _picked(value: Any, section: Section, plane: SlicePlane) -> Any:
    """*value* for *section*: its entry when it is a dict of section ids, the
    call's answer when it is a callable of ``(section, plane)``."""
    held = for_section(value, section)
    if callable(held) and not isinstance(held, (Image, Transform)):
        return held(section, plane)
    return held


def _fixed_image(value: Any, section: Section) -> Image:
    if isinstance(value, Image):
        return value
    if isinstance(value, str):
        return section.image(value)
    array = np.asarray(value)
    step = section.mm_per_px
    width, height = section.fit_size
    if array.shape[:2] != (height, width):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"a fixed array is on the fit grid, ({height}, {width}); got {array.shape}",
        )
    return Image.from_spacing(array, (step, step))


def _moving_image(value: Any, section: Section, plane: SlicePlane) -> Image:
    if isinstance(value, Image):
        return value
    return _atlas(section).reslice(plane, value)


def _atlas(section: Section) -> Atlas:
    """The library atlas of *section*'s job."""
    from langslice.library.atlas import Atlas

    return Atlas(section.reach.run, section.reach.records)


def _with_channels(
    fixed: Image, moving: Image, channels: Sequence[Channel], section: Section, plane: SlicePlane
) -> tuple[Image, Image]:
    """*fixed* and *moving* with each of *channels* stacked on as a further
    channel: its section image (``NOT_FOUND`` for one the section lacks) and
    its atlas image at *plane* (``BAD_ARGUMENT`` for one the atlas lacks)."""
    fixed_layers, moving_layers = [fixed.array], [moving.array]
    for channel in channels:
        fixed_layers.append(section.image(channel.section_image).array)
        moving_layers.append(_atlas(section).reslice(plane, channel.atlas_image).array)
    stack_fixed = np.stack([np.asarray(layer, np.float32) for layer in fixed_layers], axis=-1)
    stack_moving = np.stack([np.asarray(layer, np.float32) for layer in moving_layers], axis=-1)
    return fixed.with_array(stack_fixed), moving.with_array(stack_moving)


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


def _metrics(single: Any, inputs: RegistrationInputs) -> Any:
    """The metric a method is called with: *single* (the caller's one
    metric, or None) for every channel the inputs leave to the method's own,
    each channel's own metric kept."""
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
    return section.transform(plane, start=value)


def _fixed_mask(value: Any, section: Section) -> Any:
    """A section mask (a ``SectionMask``, or a fit-grid array) as its weights
    on the fit grid (``BAD_ARGUMENT`` for another section's or another
    shape); an ``Image`` or None as it is."""
    from langslice.library.masks import as_section_mask

    if value is None or isinstance(value, Image):
        return value
    return np.asarray(as_section_mask(value, section).weights, dtype=np.float32)


def _moving_mask(value: Any, section: Section, plane: SlicePlane) -> Any:
    """An ``AtlasMask`` as its pixels on the native plane at *plane*; an
    array or an ``Image`` as it is."""
    from langslice.library.masks import AtlasMask

    if value is None or isinstance(value, (Image, np.ndarray)):
        return value
    if not isinstance(value, AtlasMask):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "moving_mask is an AtlasMask, a bool array on the native plane or an Image",
        )
    run = section.reach.run
    return value.on(section, plane.on(run.workspace.atlas, run.state.plane))


Candidates = list[tuple[float | None, tuple[float, float] | None]]


def planes_near(
    near: Section | SlicePlane,
    *,
    shifts_mm: Sequence[float] = (-0.3, 0.0, 0.3),
    tilts_deg: Sequence[float] = (-6.0, 0.0, 6.0),
) -> list[SlicePlane]:
    """Candidate planes about a plane (a ``SlicePlane``, or a section's own):
    its position moved by every one of *shifts_mm* along the slicing axis and
    its angles by every pair of *tilts_deg* (pitch, yaw); by default STalign
    2.0's plane search grid (Clifton et al. 2023), 27 planes. ``register(...,
    at=planes_near)`` fits each section at its own; a callable such as
    ``lambda s: planes_near(s, shifts_mm=(-0.1, 0.0, 0.1), tilts_deg=(-2.0, 0.0, 2.0))``
    a finer grid."""
    plane = near if isinstance(near, SlicePlane) else near.slice_plane
    return [
        SlicePlane(plane.position_mm + float(shift), plane.pitch_deg + pitch, plane.yaw_deg + yaw)
        for pitch in map(float, tilts_deg)
        for yaw in map(float, tilts_deg)
        for shift in shifts_mm
    ]


def plane_of(proposal: Proposal) -> SlicePlane:
    """The plane a proposal is held at (its candidate plane), else its section's own."""
    own = proposal.section.slice_plane
    position = own.position_mm if proposal.plane_mm is None else float(proposal.plane_mm)
    angles = own.angles if proposal.at_angles is None else proposal.at_angles
    return SlicePlane(position, float(angles[0]), float(angles[1]))


def matched_fraction(
    *, fixed: str = "preprocessed", moving: str = "nissl"
) -> Callable[[Proposal], float]:
    """A score of proposals (``Proposals.best_per_section(score)``): the share
    of the section image *fixed*'s variance that the atlas image *moving*,
    read under the proposal at its plane and mapped into the section's
    intensities by a gain and an offset per channel (least squares), explains,
    over every fit-grid pixel: 1 is a perfect match, 0 none."""

    def score(proposal: Proposal) -> float:
        section = proposal.section
        native = _atlas(section).reslice(plane_of(proposal), moving)
        under = native.values(proposal.map).reshape(-1, 1 if native.array.ndim == 2 else -1)
        width, height = section.fit_size
        step = section.mm_per_px
        rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
        points = np.stack([cols * step, rows * step], -1)
        seen = section.image(fixed).values_at(points).reshape(height * width, -1)
        return explained_variance(seen, under)

    return score


def explained_variance(fixed: np.ndarray, moving: np.ndarray) -> float:
    """``1 - SSE / SST`` of *fixed* ``(n, C)`` fitted by ``[1, moving]``
    ``(n, K)`` per channel (least squares), the channels' errors and
    variances summed; 0 for a constant *fixed*."""
    basis = np.concatenate([np.ones((len(moving), 1)), moving], 1)
    coefficients, *_ = np.linalg.lstsq(basis, fixed, rcond=None)
    residual = fixed - basis @ coefficients
    total = float(np.sum((fixed - fixed.mean(0)) ** 2))
    return 1.0 - float(np.sum(residual**2)) / total if total > 0 else 0.0


def _planes(at: Any) -> Candidates | Callable[[Section], Candidates]:
    """*at* as candidate planes: :func:`candidate_planes`'s forms,
    :class:`SlicePlane` (one or a list), or a callable of the section giving
    its own."""
    if callable(at) and not isinstance(at, SlicePlane):
        return lambda section: _fixed_planes(at(section))
    return _fixed_planes(at)


def _fixed_planes(at: Any) -> Candidates:
    """*at* as one list of candidate planes (:func:`_planes`)."""
    if isinstance(at, SlicePlane):
        at = [at]
    if isinstance(at, Iterable) and not isinstance(at, (str, bytes)):
        held = list(at)
        if held and all(isinstance(item, SlicePlane) for item in held):
            return [(item.position_mm, item.angles) for item in held]
        return candidate_planes(held)
    return candidate_planes(at)


@plain_numbers
def register(
    sections: Any,
    method: RegistrationMethod,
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
    at: Any = None,
    at_once: int | None = None,
) -> Proposals:
    """Register each section (a ``Section`` or a list of them) with *method*
    at each candidate plane, as proposals not written.

    The stages, each a public call: *fixed* is a section image's name
    (``section.image(name)``), an ``Image`` or a fit-grid array; *moving* an
    atlas image's name, ``annotation``, a volume on the atlas grid (each
    through ``job.atlas.reslice(plane, image=...)``) or an ``Image``;
    *channels* adds pairs of a section image and an atlas image as further
    channels (``(section_image, atlas_image[, weight])`` or a dict with
    ``metric`` and ``normalize`` too; :mod:`langslice.engines._shared.channels`),
    each at its weight and metric; *preprocess* runs the caller's steps in order, each a
    callable of a :class:`~langslice.core.geometry.registration.RegistrationInputs`
    that returns one (``Regrid``, ``RescaleMovingIntensity``,
    ``MaskMovingImage``, ``FootprintMasks``, ``WindowFixedIntensity``,
    ``EdgeChannel``; ``StainPreparation()`` is LangSlice's stain-fit
    preparation, those six in order; none runs by default);
    ``method.register(...)`` fits with
    *initial_transform* (the section's placement at the plane by default,
    ``section.transform(plane)``; a ``Transform``, a transform proposal or a
    fit-grid-to-native matrix, or ``"current"`` for its placement and
    deformation), *fixed_mask* (a ``SectionMask``, a fit-grid array or an
    ``Image``), *moving_mask* (an ``AtlasMask``, a native-plane array or an
    ``Image``), *metric*, *regularizer* and *weights*, each as the method
    takes it (no mask by default: every pixel is compared). *weights*, and
    a *metric* given as a sequence, hold one entry for the first pair and
    one for each of *channels*, in order (``BAD_ARGUMENT`` for another
    count); a channel a preprocessing step adds carries its own
    (``EdgeChannel``'s weight, the first pair's metric). Then
    ``section.proposal_from(result, plane, taper=)`` makes the proposal
    (*taper* weighs a deformation the method added, ``SectionMask.taper``;
    a restricted fit is ``fixed_mask=SectionMask.from_regions(s, r).grow(300)``,
    ``moving_mask=AtlasMask.from_regions(r).grow(300)``,
    ``taper=SectionMask.from_regions(s, r).grow(300).taper(300)``). Every slot
    takes a dict ``{section id: value}`` for one per section, and a callable
    ``f(section, plane)`` for one made per section and plane.

    *at* is None (each section's own plane), a position in millimetres or
    several, ``(position_mm, (pitch_deg, yaw_deg))`` pairs, ``SlicePlane`` s,
    ``job.atlas.planes(...)``, or a callable of the section giving its own
    (:func:`planes_near`). *at_once* fits run together on threads
    (the method's ``parallel_fits`` by default, else one). A candidate that
    fails is in ``.failed`` with its refusal: ``BAD_ARGUMENT`` when its
    inputs cannot be made, ``FIT_FAILED`` when a step, the method or the
    proposal fails. Each slot's callable is called once per candidate."""
    planes = _planes(at)
    held_channels = channels_of(channels)
    together = int(getattr(method, "parallel_fits", 1) if at_once is None else at_once)

    def fit(section: Section, position: float | None, angles: Any) -> Proposal:
        own = section.slice_plane
        plane = SlicePlane(
            own.position_mm if position is None else float(position),
            *(own.angles if angles is None else (float(angles[0]), float(angles[1]))),
        )
        return _registered(section, plane, None if position is None and angles is None else plane)

    def _registered(section: Section, plane: SlicePlane, explicit: SlicePlane | None) -> Proposal:
        reach = section.reach
        digest = digest_now(reach, reach.records.get(section.id))
        label = f"{type(method).__name__} of {section.id}"
        log = reach.run.job.engine_log
        pairs = 1 + len(held_channels)
        try:
            fixed_value = _picked(fixed, section, plane)
            moving_value = _picked(moving, section, plane)
            fixed_image = _fixed_image(fixed_value, section)
            moving_image = _moving_image(moving_value, section, plane)
            if held_channels:
                fixed_image, moving_image = _with_channels(
                    fixed_image, moving_image, held_channels, section, plane
                )
            given_weights = for_section(weights, section)
            given_metric = for_section(metric, section)
            single = given_metric if _single(given_metric) else None
            inputs = RegistrationInputs(
                fixed=fixed_image,
                moving=moving_image,
                initial_transform=_initial(
                    _picked(initial_transform, section, plane), section, plane
                ),
                fixed_mask=_fixed_mask(_picked(fixed_mask, section, plane), section),
                moving_mask=_moving_mask(_picked(moving_mask, section, plane), section, plane),
                labels=_atlas(section).reslice(plane, "annotation") if preprocess else None,
                weights=_per_pair(given_weights, pairs, "weights")
                if given_weights is not None
                else (1.0, *(channel.weight for channel in held_channels))
                if held_channels
                else None,
                metric=_per_pair(given_metric, pairs, "metric")
                if not _single(given_metric)
                else (None, *(channel.metric for channel in held_channels))
                if held_channels
                else None,
                keep_values=(False, *(not channel.normalize for channel in held_channels)),
            )
            taper_value = _picked(taper, section, plane)
        except RefusedError:
            raise
        except ENGINE_FAILURES as exc:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{section.id}: the registration's inputs could not be made "
                f"({type(exc).__name__}: {exc}); check that fixed, moving, channels= and "
                "the masks are images this section and the atlas have, one size per side",
            ) from exc
        try:
            with engine_output(log, label):
                for step in preprocess:
                    inputs = step(inputs)
                result = method.register(
                    inputs.fixed,
                    inputs.moving,
                    initial_transform=inputs.initial_transform,
                    fixed_mask=inputs.fixed_mask,
                    moving_mask=inputs.moving_mask,
                    metric=_metrics(single, inputs),
                    regularizer=for_section(regularizer, section),
                    weights=inputs.weights,
                )
        except RefusedError:
            raise
        except ENGINE_FAILURES as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                message=f"{section.id}: "
                + failure_message(f"{type(exc).__name__}: {exc}", log, f"the {label} failed"),
            ) from exc
        try:
            return section.proposal_from(
                result,
                None if explicit is None else plane,
                digest=digest,
                taper=taper_value,
                record={
                    "fixed": _named(fixed_value),
                    "moving": _named(moving_value),
                    "channels": [channel.payload() for channel in held_channels],
                    "preprocess": [_named(step) for step in preprocess],
                    "metric": _named(given_metric),
                    "weights": None if inputs.weights is None else list(inputs.weights),
                    "masks": [fixed_mask is not None, moving_mask is not None],
                    "position_mm": plane.position_mm,
                    "angles": list(plane.angles),
                },
            )
        except RefusedError:
            raise
        except ENGINE_FAILURES as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"{section.id}: the {label}'s result did not become a proposal "
                f"({type(exc).__name__}: {exc}); a method returns a RegistrationResult "
                "whose transform maps the section's millimetres to the atlas's",
            ) from exc

    return fit_each(sections, planes, fit, at_once=together, engine=type(method).__name__)
