"""``langslice.register``: a registration method over sections, and the loop every engine call
runs its sections through.

Each stage is a public call that works alone: the fixed image (``section.image(name)``), the
moving image (``job.atlas.reslice(plane, name)``), ``method.register(fixed, moving, ...)`` and
``section.registration_from(result)``; :func:`register` only orders them for each section.
"""

from __future__ import annotations

import contextvars
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import Metric, RegistrationMethod, RegistrationResult
from langslice.core.geometry.transforms import Transform
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.engines import estimates
from langslice.engines.estimates import FitEstimate
from langslice.job.activity import Work
from langslice.job.given_images import fixed_image_from, moving_image_from
from langslice.job.registration import Failed, Registration, Registrations, digest_now

if TYPE_CHECKING:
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
"""What a method raises when its fit fails (LangSlice's own raise these: an engine's error, a GPU
out of memory, inputs the method cannot take); any other exception is a bug and is raised as it
is."""

FAILURE_CHARS = 240
"""The most characters of an engine error's first line a refusal repeats."""

FixedGiven = str | Sequence[str] | Image | np.ndarray
"""A fixed image: a section image's name, names stacked as channels, an ``Image`` in the
section's millimetres or an array on the fixed image grid (channels last)."""

MovingGiven = str | Image | np.ndarray
"""A moving image: an atlas image's name, ``annotation``, a volume on the atlas grid, an array on
the plane's native pixels (channels last) or an ``Image`` in atlas micrometres."""

InitialTransform = Transform | Registration | Literal["current"] | None
"""Where a fit starts: None (the section's placement), a ``Transform``, a registration of the
section holding a transform, or ``"current"`` (its placement and deformation)."""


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
            "sections is a Section or a list of them (job.section(name), job.sections)",
        )
    jobs = {str(Path(item.reach.run.job.layout.folder).resolve()) for item in found}
    if len(jobs) > 1:
        raise RefusedError(
            f"the sections belong to {len(jobs)} jobs: call the engine once per job",
        )
    return found


def fit_each(
    sections: Section | Sequence[Section],
    fit: Callable[[Section], Registration],
    *,
    at_once: int = 1,
    engine: str,
    facts: Mapping[str, Any] | None = None,
) -> Registrations:
    """``fit(section)`` for every section: the registrations made, and each failed section with
    its refusal, in the order of the sections.

    *at_once* sections run together on threads (so the engine service's GPU slots fit a stack's
    sections side by side). The call is a ``Work`` of the job's events named *engine* (the
    window shows it), with *facts* on its start; a call of more than one section also tells how
    far it is, a line per section on standard error.
    """
    held = sections_of(sections)
    told = Work.start(engine, "fit", held, len(held), **(facts or {}))
    lock = threading.Lock()
    ended = [0]

    def one(section: Section) -> Registration | Failed:
        begun = time.monotonic()
        try:
            made: Registration | Failed = fit(section)
            outcome = "done"
        except RefusedError as refusal:
            made = Failed(section.id, None, None, refusal)
            outcome = f"failed: {refusal.message}"
        with lock:
            ended[0] += 1
            done = ended[0]
        if len(held) > 1:
            seconds = time.monotonic() - begun
            tell(f"[{engine}] {done}/{len(held)} {section.id} {outcome} in {seconds:.1f} s")
        told.step(section, outcome, done)
        return made

    if at_once <= 1 or len(held) <= 1:
        results = [one(section) for section in held]
    else:
        with ThreadPoolExecutor(min(at_once, len(held)), thread_name_prefix="fit") as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, one, section) for section in held
            ]
        results = [future.result() for future in futures]
    refused = [made for made in results if isinstance(made, Failed)]
    told.end(failed=len(refused))
    return Registrations([made for made in results if isinstance(made, Registration)], refused)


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


def _initial(value: InitialTransform, section: Section) -> Transform:
    if value is None:
        return section.transform()
    if isinstance(value, Transform):
        return value
    if isinstance(value, Registration):
        return section.transform(initial_transform=value)
    if value == "current":
        return section.transform(deformation=True)
    raise RefusedError(
        "initial_transform is None, a Transform, a registration of the section "
        f'(section.transform_from(matrix)) or "current"; got {type(value).__name__}',
    )


def _fixed_mask(value: Image | np.ndarray | None, section: Section) -> Image | None:
    """A fixed image grid array (bool, or weights in 0..1) as its weights on the section's fixed
    image grid, which a method reads onto whatever grid the fixed image has; an ``Image`` or None
    as it is."""
    from langslice.job.masks import mask_weights

    if value is None or isinstance(value, Image):
        return value
    step = section.spacing_mm
    return Image.from_spacing(mask_weights(value, section), (step, step))


def _moving_mask(value: Image | np.ndarray | None, section: Section) -> Image | None:
    """A bool array on the section's native plane as an ``Image`` there; an ``Image`` or None as
    it is; refused for anything else."""
    if value is None or isinstance(value, Image):
        return value
    native = _annotation(section)
    if not isinstance(value, np.ndarray) or value.shape[:2] != native.shape[:2]:
        raise RefusedError(
            f"moving_mask is a bool array on the native plane {native.shape[:2]} or an Image",
        )
    return native.with_array(np.asarray(value, np.float32))


def _annotation(section: Section) -> Image:
    from langslice.job.atlas import Atlas

    return Atlas(section.reach.run, section.reach.records).reslice(
        section.slice_plane, "annotation"
    )


def _damage_left_out(given: Image | None, section: Section) -> Image | None:
    """*given* times 0 on the section's marked damage widened by its margin (``damage_zone``),
    on *given*'s grid, or on the native plane without one; *given* while nothing is marked."""
    from langslice.job.masks import damage_zone

    if not section.damaged_regions:
        return given
    kept = _annotation(section).with_array((~damage_zone(section)).astype(np.float32))
    if given is None:
        return kept
    return given.with_array(np.asarray(given.array, np.float32) * _read_on(kept, given))


def _read_on(mask: Image, grid: Image) -> np.ndarray:
    """*mask*'s values at *grid*'s pixels (nearest, 1 off the mask), ``(rows, cols)``."""
    if mask.shape == grid.shape and np.allclose(mask.affine, grid.affine):
        return np.asarray(mask.array, np.float32)
    points = grid.index_to_physical(grid.index_grid())
    return np.asarray(mask.values_at(points, order=0, fill=1.0), np.float32)


@dataclass(frozen=True)
class _Arguments:
    """One :func:`register` call's arguments but the method, and a section's fit from them."""

    fixed: FixedGiven
    moving: MovingGiven
    initial_transform: InitialTransform
    fixed_mask: Image | np.ndarray | None
    moving_mask: Image | np.ndarray | None
    metric: Metric | Sequence[Metric] | None
    weights: Sequence[float] | None
    damage: bool

    def registered(self, section: Section, method: RegistrationMethod) -> Registration:
        """The section's registration by *method*."""
        reach = section.reach
        digest = digest_now(reach, reach.records.get(section.id))
        label = f"{type(method).__name__} of {section.id}"
        try:
            fixed = fixed_image_from(self.fixed, section)
            moving = moving_image_from(self.moving, section, section.slice_plane)
            initial = _initial(self.initial_transform, section)
            fixed_mask = _fixed_mask(self.fixed_mask, section)
            moving_mask = _moving_mask(self.moving_mask, section)
            if self.damage:
                moving_mask = _damage_left_out(moving_mask, section)
        except INPUT_FAILURES as exc:
            raise RefusedError(
                f"{section.id}: the registration's inputs could not be made "
                f"({type(exc).__name__}: {exc}); check that fixed, moving and the masks are "
                "images this section and the atlas have, one size per side",
            ) from exc
        try:
            result = method.register(
                fixed,
                moving,
                initial_transform=initial,
                fixed_mask=fixed_mask,
                moving_mask=moving_mask,
                metric=self.metric,
                weights=None if self.weights is None else tuple(self.weights),
            )
        except FIT_FAILURES as exc:
            raise RefusedError(f"{section.id}: the {label} failed: {_failure(exc)}") from exc
        given: object = result.transform if isinstance(result, RegistrationResult) else result
        if not isinstance(given, Transform):
            raise RefusedError(
                f"{section.id}: the {label}'s result did not become a registration (its transform "
                f"is a {type(given).__name__}); a method returns a RegistrationResult whose "
                "transform maps the section's millimetres to the atlas's micrometres",
            )
        try:
            return section.registration_from(
                result, digest=digest, record={"settings": repr(method)}
            )
        except ValueError as exc:
            raise RefusedError(
                f"{section.id}: the {label}'s result did not become a registration "
                f"({type(exc).__name__}: {exc}); a method returns a RegistrationResult whose "
                "transform maps the section's millimetres to the atlas's micrometres",
            ) from exc


def _check_method(method: object) -> None:
    """Refuse a *method* no fit could run, before any fit does: one with no ``register``, a
    ``parallel_fits`` that is not an int, or a method's class handed over in place of an
    instance of it."""
    if isinstance(method, type):
        raise RefusedError(
            f"method is an instance such as {method.__name__}(); {method.__name__} is the class",
        )
    if callable(getattr(method, "register", None)) and isinstance(
        getattr(method, "parallel_fits", 1), int
    ):
        return
    shown = repr(method) if isinstance(method, (str, int, float)) else type(method).__name__
    raise RefusedError(
        "method is an object with register(fixed, moving, ...) and optionally parallel_fits (an "
        "int), such as langslice.ElastixAffineRegistration() or "
        f"langslice.FireantsSyNRegistration(); got {shown}",
    )


def parallel_fits(method: RegistrationMethod) -> int:
    """How many sections *method* fits together on threads: its ``parallel_fits``, else one."""
    held = getattr(method, "parallel_fits", 1)
    return held if isinstance(held, int) else 1


@dataclass(frozen=True)
class _Ahead:
    """A call's plan for its estimate, and the estimate (None when nothing measured it)."""

    plan: estimates.Planned
    estimate: FitEstimate | None


def _ahead(
    arguments: _Arguments,
    method: RegistrationMethod,
    sections: list[Section],
    *,
    fresh: bool = False,
) -> _Ahead | None:
    """The estimate of a call over *sections*, from the first one; None when its inputs cannot
    be made."""
    section = sections[0]
    try:
        shape = fixed_image_from(arguments.fixed, section).shape
    except (RefusedError, *INPUT_FAILURES):
        return None
    plan = estimates.planned(
        type(method).__name__,
        method,
        pixels=int(np.prod(shape[:2])),
        fits=len(sections),
        at_once=parallel_fits(method),
    )

    def run(short: RegistrationMethod) -> object:
        return arguments.registered(section, short)

    try:
        return _Ahead(plan, estimates.estimated(plan, method, run, fresh=fresh))
    except RefusedError:
        return _Ahead(plan, None)


@plain_numbers
def register(
    sections: Section | Sequence[Section],
    method: RegistrationMethod,
    *,
    fixed: FixedGiven = "preprocessed",
    moving: MovingGiven = "nissl",
    initial_transform: InitialTransform = None,
    fixed_mask: Image | np.ndarray | None = None,
    moving_mask: Image | np.ndarray | None = None,
    metric: Metric | Sequence[Metric] | None = None,
    weights: Sequence[float] | None = None,
    damage: bool = True,
) -> Registrations:
    """Register each section (a ``Section`` or a list of them) at its own plane with *method*, as
    registrations not written. Every argument holds for every section; a setting of one
    section's own is a call of its own.

    - *method*: any object with ``register(fixed, moving, ...)``, a solver of your own included;
      its ``parallel_fits``, where it has one, is how many fits run together on threads.
    - *fixed*: a section image's name, a list of names (stacked as channels), an ``Image`` in the
      section's millimetres or a fixed image grid array (channels last for several).
    - *moving*: an atlas image's name, ``annotation``, a volume on the atlas grid (each through
      ``job.atlas.reslice(plane, image=...)``), an array on the plane's native pixels (that
      reslice's shape, channels last for several) or an ``Image`` in atlas micrometres.
      Anything else a fit should compare (an edge channel, intensities brought to 0..1, a
      coarser grid) is an image or array you make and give here.
    - *initial_transform*: None (the section's placement), a ``Transform``, a registration
      holding a transform (``section.transform_from(matrix)``), or ``"current"`` (placement and
      deformation).
    - *fixed_mask*: a fixed image grid array (bool, or weights in 0..1) or an ``Image``;
      *moving_mask*: a bool array on the section's native plane (``section.plane.mask(regions)``)
      or an ``Image``. No mask by default.
    - *damage*: the section's marked damage (``mark_damage``), widened by
      ``damage_margin_um(section)``, is left out of the moving side: the method's moving mask is
      *moving_mask* (every pixel without one) times 0 there. False compares the marked regions
      too.
    - *metric*, *weights*: as the method takes them, one entry per channel for a sequence.

    Before the fits, the call says on standard error what it will cost on this computer
    (:func:`estimate`; ``LANGSLICE_ESTIMATES=off`` stops it). A failed section is in ``.failed``
    with its refusal, which says why: its inputs cannot be made, the method fails, or its result
    cannot be stored. An exception the method raises that is not a fit's failure (a bug in a
    method of your own) is raised as it is.
    """
    _check_method(method)
    held = sections_of(sections)
    arguments = _Arguments(
        fixed, moving, initial_transform, fixed_mask, moving_mask, metric, weights, damage
    )
    name = type(method).__name__
    ahead = _ahead(arguments, method, held) if estimates.switched_on() else None
    if ahead is not None and ahead.estimate is not None:
        tell(estimates.said(ahead.estimate))
    begun = time.monotonic()
    facts = None if ahead is None or ahead.estimate is None else ahead.estimate.facts()

    def fit(section: Section) -> Registration:
        return arguments.registered(section, method)

    made = fit_each(held, fit, at_once=parallel_fits(method), engine=name, facts=facts)
    if ahead is not None and made and not made.failed:
        elapsed = time.monotonic() - begun
        estimates.observe(ahead.plan, elapsed)
        if ahead.estimate is not None and ahead.plan.fits > 1:
            tell(
                f"[{name}] took {estimates.duration(elapsed)}; "
                f"estimated {estimates.duration(ahead.estimate.call_s)}"
            )
    return made


def estimate(
    sections: Section | Sequence[Section],
    method: RegistrationMethod,
    *,
    fixed: FixedGiven = "preprocessed",
    moving: MovingGiven = "nissl",
    initial_transform: InitialTransform = None,
    fixed_mask: Image | np.ndarray | None = None,
    moving_mask: Image | np.ndarray | None = None,
    metric: Metric | Sequence[Metric] | None = None,
    weights: Sequence[float] | None = None,
    damage: bool = True,
    fresh: bool = False,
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
    arguments = _Arguments(
        fixed, moving, initial_transform, fixed_mask, moving_mask, metric, weights, damage
    )
    ahead = _ahead(arguments, method, sections_of(sections), fresh=fresh)
    return None if ahead is None else ahead.estimate
