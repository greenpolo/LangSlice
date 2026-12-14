"""FireANTs as a script calls it: ``langslice.engines.fireants`` (SyN or
Greedy), the one fit of a section with settings of the caller's that it runs
(:func:`fit_record`), and ``langslice.engines.fireants_affine``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.atlas.images import resolve_image
from langslice.core.failures import ENGINE_FAILURES
from langslice.core.fits import deformation
from langslice.core.fits.deformable.building import finish_fit
from langslice.core.fits.deformable.record import DeformableRecord
from langslice.core.fits.deformable.render import composed_native_grid
from langslice.core.fits.deformable.settings import (
    FitSettings,
    Method,
    StainMetric,
    neighbourhood_um_for,
)
from langslice.core.fits.engine_log import engine_output, failure_message
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections import images as images_
from langslice.core.sections.damage import exclusions
from langslice.engines._fireants.engine import fit_device, run_affine, run_engine
from langslice.engines._fireants.fit import run_prepared
from langslice.engines._fireants.jobs import Choice
from langslice.engines._fireants.options import DETAILS, METHODS, METRICS, refuse_without_engine
from langslice.engines._shared.affine import affine_fit
from langslice.engines._shared.candidates import (
    atlas_left_out,
    candidate_planes,
    fit_each,
    for_section,
    mask_for,
    section_mask,
    start_params,
)
from langslice.engines._shared.channels import Channel, channels_of, checked, on_grid
from langslice.engines._shared.inputs import estimated_block, inputs_block, resolved_atlas_image
from langslice.engines._shared.regions import region_entries
from langslice.engines._shared.stain import prepare_fit
from langslice.library.proposal import digest_now, map_proposal, params_proposal
from langslice.runtime.gpu import gpu_slots
from langslice.tools.changing import masks as ops_masks
from langslice.tools.changing.images import check_image
from langslice.tools.refusal import named_section

if TYPE_CHECKING:
    from collections.abc import Callable

    from langslice.core.fits.deformable.building import EngineInputs, EngineResult, PreparedFit
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job
    from langslice.library.proposal import Proposal
    from langslice.library.proposals import Proposals
    from langslice.library.section import Section


def default_settings(workspace: Workspace) -> FitSettings:
    """FireANTs' default settings (a
    :class:`~langslice.core.fits.deformable.settings.FitSettings`:
    Nissl, 80 um smoothness, mutual information and edges, standard detail),
    the base :func:`fireants` changes."""
    return Choice(fit_section=images_.PREPROCESSED, fit_atlas="nissl").settings(
        (), (), brain_scale=workspace.brain_scale
    )


def fit_record(
    job: Job,
    workspace: Workspace,
    section: Any,
    settings: Any,
    *,
    start: str = "linear",
    mask: str = "none",
    marked: bool = True,
    section_image: str = images_.PREPROCESSED,
    weights: Any = None,
    atlas_excluded: Any = None,
    runner: Callable[[PreparedFit], EngineResult] | None = None,
    channels: Sequence[Channel] = (),
) -> DeformableRecord:
    """One FireANTs SyN fit of the section with *settings* (a
    :class:`~langslice.core.fits.deformable.settings.FitSettings`: a stain fit,
    any
    smoothness, detail, atlas image, metric, edge channel, regions), written
    nowhere: the record (``field_mm`` the residual over the section's linear
    placement, composed onto its applied deformation with *start*
    ``current``). Its ``provenance`` holds the fit's ``inputs`` and
    ``estimated`` blocks (:mod:`langslice.core.fits.inputs`).

    *mask* is ``"none"`` or the name of one of the section's masks
    (:mod:`langslice.tools.changing.masks`): its weights, thresholded at 0.5,
    narrow the
    section mask (:func:`langslice.engines._shared.stain.prepare_fit`);
    *marked* adds the section's marked damage regions to the settings'
    ``exclude``, as every native fit leaves them out. *weights* (the fit
    grid's, a script's section mask) take *mask*'s place, and
    *atlas_excluded* is atlas left out on the native plane (a script's atlas
    mask). *runner* fits the prepared fit in place of FireANTs (an engine of
    the caller's, or FireANTs with settings of its own). *channels* are pairs
    of images compared besides the first
    (:mod:`langslice.engines._shared.channels`).

    Refused: ``NOT_FOUND``, ``ENGINE_UNAVAILABLE``, ``BAD_ARGUMENT`` (settings
    that are not a FireANTs stain fit, a start that is neither), ``PRECONDITION``
    (``current`` without a deformation), ``STALE_INPUT``, ``FIT_FAILED`` (the
    engine or the masks failed, the message says how).
    """
    record = named_section(job.state, section)
    if (
        not isinstance(settings, FitSettings)
        or settings.engine != "fireants"
        or (settings.section_image != "stain" or settings.labels != "none")
    ):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message="settings are a FireANTs stain fit's FitSettings "
            "(engine fireants, section_image stain, labels none).",
        )
    if start not in tuple(deformation.FitStart):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message="start is 'linear' or 'current'.")
    refuse_without_engine()
    label = str(mask or ops_masks.NO_MASK).strip()
    if weights is None:
        weights = ops_masks.section_weights(job, record, label)
    try:
        grid = deformation.fit_grid(job.state, workspace, record)
    except (ValueError, OSError) as exc:
        raise RefusedError(RefusalCode.PRECONDITION, message=f"{record.id}: {exc}") from exc
    previous = None
    if start == deformation.FitStart.CURRENT:
        previous = job.deformations.current(job.state, record)
        if previous is None:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                message=f"{record.id} has no deformation to start from.",
            )
    image_name = check_image(job, workspace, [record], section_image)
    channels = checked(job, workspace, [record], channels)
    _kept, dropped = exclusions(record, tuple(str(name) for name in settings.structures))
    if marked:
        settings = replace(
            settings,
            exclude=tuple(dict.fromkeys((*settings.exclude, *dropped))),
        )
    try:
        image, _look = deformation.section_image(workspace, job.state, grid, image_name)
        prepared = prepare_fit(
            image,
            workspace.atlas,
            grid.placement,
            settings,
            previous=previous,
            section_weights=weights,
            atlas_excluded=atlas_excluded,
            channels=on_grid(workspace, job.state, grid, channels),
        )
        with engine_output(job.engine_log, f"FireANTs fit of {record.id}"):
            outcome = (
                run_prepared(prepared) if runner is None else finish_fit(prepared, runner(prepared))
            )
    except ENGINE_FAILURES as exc:
        raise RefusedError(
            RefusalCode.FIT_FAILED,
            message=f"{record.id}: "
            + failure_message(
                f"{type(exc).__name__}: {exc}",
                job.engine_log,
                f"the FireANTs fit of {record.id} failed",
            ),
        ) from exc
    block = inputs_block(
        job.state,
        workspace,
        record,
        section_image=image_name,
        atlas_image=str(settings.atlas_image),
        mask=label,
        damage=[str(name) for name in dropped] if marked else [],
        restrict_to=[str(name) for name in settings.structures],
        resolved=resolved_atlas_image(workspace, str(settings.atlas_image)),
        channels=channels,
    )
    estimated = estimated_block(outcome)
    outcome.provenance = {
        **outcome.provenance,
        "inputs": block.payload(),
        "estimated": None if estimated is None else estimated.payload(),
    }
    return outcome


def fireants_proposal(
    section: Section,
    *,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    mask: Any = None,
    atlas_mask: Any = None,
    smoothness_um: float = 80.0,
    metric: str = "mutual_information",
    edges: bool = True,
    detail: str = "standard",
    start: str = "linear",
    marked: bool = True,
    method: str = "syn",
    options: Any = None,
    runner: Callable[[PreparedFit], EngineResult] | None = None,
    engine: str = "fireants",
    channels: Any = None,
) -> Proposal:
    """Run FireANTs SyN on *section* (with *options* over its settings, or
    *runner* in its place, named *engine*) and return its deformation as a
    proposal, with the digest of the section as the fit found it."""
    reach = section.reach
    record = reach.records.get(section.id)
    digest = digest_now(reach, record)
    workspace = reach.run.workspace
    label, weights = section_mask(mask, section)
    left_out_pixels = atlas_left_out(reach, record, atlas_mask)
    held_channels = channels_of(channels)
    if str(metric) not in METRICS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"metric is one of {list(METRICS)}; got {metric!r}",
        )
    if str(method) not in METHODS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"method is one of {list(METHODS)}; got {method!r}",
        )
    if str(detail) not in DETAILS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"detail is one of {list(DETAILS)}; got {detail!r}",
        )
    try:
        regions = region_entries(workspace, reach.run.job.state, list(restrict_to))
        left_out = region_entries(workspace, reach.run.job.state, list(exclude))
        chosen = replace(
            default_settings(workspace),
            smoothness_um=float(smoothness_um),
            atlas_image=str(atlas_image),
            stain_metric=str(metric),
            stain_edges=bool(edges),
            detail=str(detail),
            method=cast("Method", str(method)),
            structures=regions,
            exclude=left_out,
        )
        resolve_image(workspace.atlas, str(chosen.atlas_image))
    except (TypeError, ValueError) as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
    held_options = dict(options or {})

    def with_options(prepared: PreparedFit) -> EngineResult:
        assert prepared.inputs is not None and prepared.settings is not None
        return run_engine(prepared.inputs, prepared.settings, held_options)

    if runner is None and held_options:
        runner = with_options

    fitted = fit_record(
        reach.run.job,
        workspace,
        record.id,
        chosen,
        start=start,
        mask=label,
        marked=bool(marked),
        section_image=str(section_image),
        weights=weights,
        atlas_excluded=left_out_pixels,
        runner=runner,
        channels=held_channels,
    )
    native_xy = np.stack(composed_native_grid(fitted, 1), axis=-1).astype(np.float64)
    settings = {
        "restrict_to": list(regions),
        "exclude": list(left_out),
        "section_image": str(section_image),
        "atlas_image": str(atlas_image),
        "mask": label,
        "smoothness_um": float(smoothness_um),
        "metric": str(metric),
        "edges": bool(edges),
        "detail": str(detail),
        "method": str(method),
        "marked": bool(marked),
        "channels": [channel.payload() for channel in held_channels],
        "options": {
            key: value if isinstance(value, (bool, int, float, str, list, tuple)) else repr(value)
            for key, value in held_options.items()
        },
    }
    meta = {
        "engine": engine,
        "start": start,
        "runtime_s": round(float(fitted.engine.get("runtime_s", 0.0)), 1),
    }
    held = fitted.provenance
    return map_proposal(
        reach,
        record,
        native_xy,
        note=(
            f"FireANTs {'Greedy' if method == 'greedy' else 'SyN'}, settings of the caller's"
            if engine == "fireants"
            else f"{engine}, the caller's engine"
        ),
        meta=meta,
        weights=fitted.weights,
        settings=settings,
        start=start,
        engine_settings=dict(fitted.engine.get("native_parameters") or {}),
        engine_version=str(fitted.engine.get("version") or ""),
        provenance={key: held.get(key) for key in ("inputs", "estimated")},
        digest=digest,
    )


@plain_numbers
def fireants(
    sections: Any,
    *,
    mask: Any = None,
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    smoothness_um: float = 80.0,
    metric: str = "mutual_information",
    detail: str = "standard",
    start: str = "linear",
    edges: bool = True,
    marked: bool = True,
    method: str = "syn",
    options: Any = None,
    channels: Any = None,
) -> Proposals:
    """FireANTs SyN (or Greedy, *method* ``greedy``) on each section at its written placement, as
    deformation proposals not written. *options* sets any argument of
    FireANTs' registration over LangSlice's (``{"iterations": [400, 200,
    100], "scales": [4, 2, 1], "optimizer_lr": 0.5, "smooth_grad_sigma":
    1.0, "smooth_warp_sigma": 0.5}``; sigmas in grid
    pixels), the proposal's ``fit`` recording them. *mask* and *atlas_mask* as
    :func:`langslice.engines.elastix` (a dict ``{section id: mask}`` gives
    each section its own); the rest are the fit's settings:
    *smoothness_um*, *metric* (``mutual_information`` or
    ``local_correlation``), *detail* (``coarse``, ``standard``, ``fine``) and
    *start* (``linear`` fits from the linear placement, ``current`` on top of
    the deformation the section holds). *channels* adds pairs of images the
    fit compares besides *section_image* and *atlas_image*: a list of
    ``(section_image, atlas_image)`` or ``(section_image, atlas_image,
    weight)``, or dicts with ``metric`` too (``mutual_information``,
    ``local_correlation`` or ``mean_squares``; the fit's *metric* when left
    out); each section image is one of the section's (``job.add_image``
    makes one) and each atlas image one of the atlas's (``job.atlas.add_image``
    adds one), each pair one more term of the loss at its weight, as the
    edge channel is."""
    held_channels = channels_of(channels)

    def fit(section: Section, _position: float | None, _angles: Any) -> Proposal:
        return fireants_proposal(
            section,
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=mask_for(mask, section),
            atlas_mask=atlas_mask if atlas_mask is None else for_section(atlas_mask, section),
            smoothness_um=smoothness_um,
            metric=metric,
            detail=detail,
            start=start,
            edges=edges,
            marked=marked,
            method=method,
            options=options,
            channels=held_channels,
        )

    return fit_each(sections, [(None, None)], fit, at_once=_at_once())


def fireants_affine_proposal(
    section: Section,
    *,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    mask: Any = None,
    atlas_mask: Any = None,
    metric: str = "mutual_information",
    edges: bool = True,
    marked: bool = True,
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    start: Any = None,
    channels: Any = None,
) -> Proposal:
    """Run FireANTs' affine on *section*, at a candidate plane when one is
    given, and return its transform as a proposal at that plane, with the
    digest of the section as the fit found it."""
    if str(metric) not in METRICS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"metric is one of {list(METRICS)}; got {metric!r}",
        )
    reach = section.reach
    record = reach.records.get(section.id)
    digest = digest_now(reach, record)
    workspace = reach.run.workspace
    refuse_without_engine()
    label, weights = section_mask(mask, section)
    chosen = cast("StainMetric", str(metric))

    def settings_of(include: Sequence[str], dropped: Sequence[str], resolved: str) -> FitSettings:
        return FitSettings(
            engine="fireants",
            atlas_image=resolved,
            section_image="stain",
            stain_metric=chosen,
            stain_edges=bool(edges),
            exclude=tuple(dropped),
            structures=tuple(include),
            neighbourhood_um=neighbourhood_um_for(workspace.brain_scale),
        )

    fitted = affine_fit(
        reach.run.job,
        workspace,
        record.id,
        label="FireANTs affine",
        settings_of=settings_of,
        fit=lambda prepared: run_affine(cast("EngineInputs", prepared.inputs), chosen),
        restrict_to=list(restrict_to),
        exclude=list(exclude),
        atlas_image=str(atlas_image),
        mask=label,
        marked=bool(marked),
        section_image=str(section_image),
        position_mm=position_mm,
        angles=angles,
        weights=weights,
        atlas_excluded=atlas_left_out(reach, record, atlas_mask, position_mm, angles),
        start=start_params(start, section),
        channels=channels_of(channels),
    )
    read = fitted.inputs
    resolved, inputs = atlas_image, None
    if read is not None:
        resolved, inputs = read.atlas_image_resolved, read.payload()
    proposal = params_proposal(
        reach,
        record,
        fitted.params,
        note="FireANTs affine, settings of the caller's",
        digest=digest,
        fit={
            "engine": "fireants",
            "registration": "affine",
            "restrict_to": list(fitted.report.get("include") or ()),
            "exclude": list(fitted.report.get("exclude") or ()),
            "atlas_image": resolved,
            "section_image": str(section_image),
            "metric": str(metric),
            "edges": bool(edges),
            "marked": bool(marked),
            "mask": label,
            "channels": [channel.payload() for channel in channels_of(channels)],
            "inputs": inputs,
            "position_mm": record.position_mm if position_mm is None else float(position_mm),
            "angles": list(record.angles if angles is None else angles),
        },
    )
    return proposal.at(position_mm=position_mm, angles=angles)


@plain_numbers
def fireants_affine(
    sections: Any,
    *,
    at: Any = None,
    mask: Any = None,
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    metric: str = "mutual_information",
    edges: bool = True,
    marked: bool = True,
    start: Any = None,
    channels: Any = None,
) -> Proposals:
    """FireANTs' affine (``AffineRegistration``) of each section at each
    candidate plane, from the section's current transform (or *start*), as
    transform proposals not written; the arguments are
    :func:`langslice.engines.elastix`'s, and *metric* is
    ``mutual_information`` or ``local_correlation``; *channels* is
    :func:`fireants`'. On the GPU when there is one."""
    planes = candidate_planes(at)
    held_channels = channels_of(channels)

    def fit(section: Section, position: float | None, angles: Any) -> Proposal:
        return fireants_affine_proposal(
            section,
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=mask_for(mask, section),
            atlas_mask=atlas_mask if atlas_mask is None else for_section(atlas_mask, section),
            metric=metric,
            edges=edges,
            marked=marked,
            position_mm=position,
            angles=None if angles is None else (float(angles[0]), float(angles[1])),
            start=start,
            channels=held_channels,
        )

    return fit_each(sections, planes, fit, at_once=_at_once())


def _at_once() -> int:
    """How many of a call's fits run together: as many as the GPU has slots
    (the engine service queues them fairly with other callers' fits), one at
    a time without a GPU."""
    return gpu_slots() if fit_device() == "cuda" else 1
