"""``langslice.register``: a registration method over sections, and the loop every engine call
runs its sections through."""

from __future__ import annotations

import contextvars
import dataclasses
import itertools
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from pydantic import JsonValue

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import Metric, RegistrationMethod, RegistrationResult
from langslice.core.geometry.transforms import Transform
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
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
        "initial_transform is None, a Transform, a registration of the section "
        f'(section.transform_from(matrix)) or "current"; got {type(value).__name__}'
    )


def _fixed_mask(value: Mask, section: Section) -> Image | None:
    """A fixed image grid array (bool, or weights in 0..1) as an ``Image`` there."""
    from langslice.job.masks import mask_weights

    if value is None or isinstance(value, Image):
        return value
    step = section.spacing_mm
    return Image.from_spacing(mask_weights(value, section), (step, step))


def _moving_mask(value: object, section: Section, *, damage: bool) -> Image | None:
    """A native plane array as an ``Image``, times 0 on the marked damage with *damage*."""
    from langslice.job.atlas import Atlas
    from langslice.job.masks import damage_margin_um, damage_mask

    native = Atlas(section.reach.run, section.reach.records).reslice(
        section.slice_plane, "annotation"
    )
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
    if mask is None:
        return kept
    if mask.shape == kept.shape and np.allclose(mask.affine, kept.affine):
        on_mask = np.asarray(kept.array, np.float32)
    else:
        points = mask.index_to_physical(mask.index_grid())
        on_mask = np.asarray(kept.values_at(points, order=0, fill=1.0), np.float32)
    return mask.with_array(np.asarray(mask.array, np.float32) * on_mask)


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
) -> Registrations:
    """Register each section (one or a list) at its own plane with *method* (any object with
    ``register(fixed, moving, ...)``), as registrations not written; every argument holds for
    every section, and marked damage stays out of the moving side unless ``damage=False``. A
    section whose inputs, fit or result fail is in ``.failed`` saying why; the call says its
    estimated cost first. The arguments are in ``ENGINES.md``.
    """
    at_once = _check_method(method)
    held = sections_of(sections)
    name = type(method).__name__
    given = None if weights is None else tuple(weights)

    def fitted(section: Section, using: RegistrationMethod) -> Registration:
        reach = section.reach
        digest = digest_now(reach, reach.records.get(section.id))
        label = f"{section.id}: the {type(using).__name__} of {section.id}"
        try:
            fixed_image = fixed_image_from(fixed, section)
            moving_image = moving_image_from(moving, section, section.slice_plane)
            initial = _initial(initial_transform, section)
            masks = (
                _fixed_mask(fixed_mask, section),
                _moving_mask(moving_mask, section, damage=damage),
            )
        except INPUT_FAILURES as exc:
            raise RefusedError(
                f"{section.id}: the registration's inputs could not be made "
                f"({type(exc).__name__}: {exc}); check that fixed, moving and the masks are "
                "images this section and the atlas have, one size per side"
            ) from exc
        begun = time.perf_counter()
        try:
            result: object = using.register(
                fixed_image,
                moving_image,
                initial_transform=initial,
                fixed_mask=masks[0],
                moving_mask=masks[1],
                metric=metric,
                weights=given,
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
