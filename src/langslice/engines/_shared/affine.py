"""An intensity affine of one section on its fit grid, whichever engine fits it.

:func:`affine_fit` refines a section's current linear placement (or its
placement at a candidate plane) and writes nothing: the section and the placed
atlas image are prepared as a deformable stain fit prepares them, and the
engine's affine (:class:`AffineResult`, Elastix's or FireANTs') is read back as
the section's six numbers (:class:`GridAffine`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.images import resolve_image
from langslice.core.atlas.regions import RegionSet, sides_for
from langslice.core.fits.engine_log import engine_output, failure_message
from langslice.core.fits.inputs import InputsBlock
from langslice.core.geometry.affine import IDENTITY_PARAMS
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.sections.damage import exclusions
from langslice.engines._shared.inputs import inputs_block
from langslice.engines._shared.regions import region_entries
from langslice.tools.changing import masks as ops_masks
from langslice.tools.changing.images import check_image
from langslice.tools.refusal import named_section

if TYPE_CHECKING:
    from langslice.core.fits.deformable.building import EngineInputs
    from langslice.core.fits.deformable.settings import FitSettings
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


MIN_REGION_SPAN = 4


@dataclass
class AffineResult:
    """An affine on the working grid's millimetres, section -> placed atlas.

    ``matrix_mm`` (3x3) maps a section point (fixed) to the placed-atlas point
    it corresponds to (moving), the direction of a deformable field:
    ``atlas_point = matrix_mm @ section_point``.
    """

    matrix_mm: np.ndarray
    native_parameters: dict[str, Any]
    runtime_s: float
    engine_version: str


@dataclass
class GridAffine:
    """One affine on the section's fit grid.

    ``params`` and ``start_params`` are the six normalized numbers (the
    section's frame, as stored); the placements map native atlas-plane pixels
    onto the fit grid (``deformable.Placement``) before and after.
    """

    params: list[float]
    start_params: list[float]
    report: dict[str, Any]
    placement: Any
    engine: dict[str, Any]
    inputs: InputsBlock | None = None


def _check_region(prepared: Any, atlas: Any, include: Sequence[str]) -> None:
    """Refuse a restricted fit whose atlas support is too small to fit."""
    if not include:
        return
    placement = prepared.placement
    sides = sides_for(include, placement.on(atlas), placement.atlas_to_section)
    mask = RegionSet.of(atlas, include).mask(prepared.native, sides)
    if prepared.excluded_mask is not None:
        mask &= ~prepared.excluded_mask
    ys, xs = np.nonzero(mask)
    span = (int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1) if xs.size else (0, 0)
    if min(span) < MIN_REGION_SPAN or xs.size < MIN_REGION_SPAN**2:
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"Region is too small for an affine fit. Select a larger region; "
            "no fit was run. "
            f"Selected atlas support: {span[0]} x {span[1]} pixels, {xs.size} pixels total.",
        )


def affine_on_grid(
    state: Stack,
    ctx: Workspace,
    record: Section,
    start_params: Sequence[float],
    *,
    settings: FitSettings,
    fit: Callable[[EngineInputs], AffineResult],
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    section_weights: np.ndarray | None = None,
    atlas_excluded: np.ndarray | None = None,
) -> GridAffine:
    """Refine one section's placement with an intensity affine (*fit*).

    Starts from *start_params* (the section's current six numbers, at the scale
    its pictures draw it, :func:`calibrate`) and never searches from scratch:
    the atlas plane is placed there on the deformable fit grid
    (``deformation.fit_grid``), the *section_image*
    (:func:`langslice.core.fits.deformation.section_image`) and the placed
    atlas image are prepared exactly as a deformable stain fit prepares them
    (section and atlas masks, excluded regions blanked, the edge channel;
    ``deformable.prepare_fit``, with *settings*), and *fit* (an engine's
    affine on the prepared inputs) fits an affine from the identity. *section_weights* (float, the
    fit grid's ``(H, W)``; a section mask's weights) narrow the section's mask: pixels under 0.5
    are left out; *atlas_excluded* (bool, the native atlas plane's) is atlas
    left out as excluded regions are. Raises on a
    placement, region or engine failure.
    """
    from langslice.core.fits import deformation
    from langslice.engines._shared.stain import prepare_fit

    start = [float(v) for v in start_params]
    grid = deformation.fit_grid(state, ctx, record, params=start)
    image, look = deformation.section_image(ctx, state, grid, section_image)
    prepared = prepare_fit(
        image,
        ctx.atlas,
        grid.placement,
        settings,
        section_weights=section_weights,
        atlas_excluded=atlas_excluded,
    )
    _check_region(prepared, ctx.atlas, include)
    assert prepared.inputs is not None
    result = fit(prepared.inputs)
    mm = grid.placement.section_mm_per_px
    to_mm = np.diag([mm, mm, 1.0])
    step = np.linalg.inv(to_mm) @ result.matrix_mm @ to_mm
    params = grid.params_after(start, step)
    fitted = replace(
        grid.placement, atlas_to_section=np.linalg.inv(step) @ grid.placement.atlas_to_section
    )
    footprint = float((prepared.native != 0).sum())
    kept = footprint - (
        float((prepared.excluded_mask & (prepared.native != 0)).sum())
        if prepared.excluded_mask is not None
        else 0.0
    )
    report: dict[str, Any] = {
        "include": list(include),
        "exclude": list(exclude),
        "atlas_kept_fraction": round(kept / footprint, 3) if footprint else 0.0,
    }
    return GridAffine(
        params=params,
        start_params=start,
        report=report,
        placement=fitted,
        engine={
            "version": result.engine_version,
            "runtime_s": round(result.runtime_s, 2),
            "section_image": look,
            "native_parameters": result.native_parameters,
        },
    )


def trial_placement(
    state: Stack,
    record: Section,
    position_mm: float | None,
    angles: tuple[float, float] | None,
) -> tuple[Stack, Section]:
    """*state* and *record* with the section moved to a candidate plane
    (None keeps its own position or angles) and its deformation dropped,
    copies the job never sees: what a fit at a candidate plane reads."""
    moved = record.model_copy(
        update={
            "position_mm": record.position_mm if position_mm is None else float(position_mm),
            "angles": record.angles if angles is None else (float(angles[0]), float(angles[1])),
            "deformation": None,
        }
    )
    trial = state.model_copy(
        update={"slices": [moved if item.id == record.id else item for item in state.slices]}
    )
    return trial, moved


def affine_fit(
    job: Job,
    workspace: Workspace,
    section: Any,
    *,
    label: str,
    settings_of: Callable[[Sequence[str], Sequence[str], str], FitSettings],
    fit: Callable[[EngineInputs], AffineResult],
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    atlas_image: str = "nissl",
    mask: str = "none",
    marked: bool = True,
    section_image: str = "preprocessed",
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    weights: Any = None,
    atlas_excluded: Any = None,
) -> GridAffine:
    """One affine of the section by an engine (*fit*, the engine's affine on
    the inputs *settings_of* prepares; *label* names it in messages) from its
    current linear placement (a deformation it holds is left out: writing the
    transform clears it), written nowhere, or with *position_mm*
    and *angles* ``(pitch_deg, yaw_deg)`` (None: the section's own) at a
    candidate plane, its in-plane start the section's current transform:
    :class:`GridAffine` (``params``, the six
    normalized numbers; ``report``; ``engine``; ``inputs``, what it read).
    *restrict_to* / *exclude*
    are region entries (checked, ``"CTX:left"`` for one side); *marked* adds
    the section's marked damage regions to *exclude*; *mask* is ``"none"`` or
    the name of one of the section's masks
    (:mod:`langslice.tools.changing.masks`), its weights under 0.5 left out; *weights* (the fit
    grid's, a script's section mask) take its place. *atlas_excluded* is atlas left out on the
    native plane (a script's atlas mask).

    Refused: ``NOT_FOUND``, ``BAD_ARGUMENT`` (an image
    the atlas does not have, a region too small), ``STALE_INPUT``,
    ``PRECONDITION``, ``FIT_FAILED``.
    """
    state = job.state
    record = named_section(state, section)
    if record.deformation or position_mm is not None or angles is not None:
        state, record = trial_placement(state, record, position_mm, angles)
    try:
        resolved = resolve_image(workspace.atlas, str(atlas_image))
    except ValueError as exc:
        raise Refused(RefusalCode.BAD_ARGUMENT, message=str(exc)) from exc
    section_image = check_image(job, workspace, [record], section_image)
    include = region_entries(workspace, job.state, list(restrict_to))
    dropped = region_entries(workspace, job.state, list(exclude))
    if weights is None:
        weights = ops_masks.section_weights(job, record, mask)
    marks: tuple[str, ...] = ()
    if marked:
        include, marks = exclusions(record, include)
        dropped = tuple(dict.fromkeys((*dropped, *marks)))
    stored = None if record.transform is None else record.transform.params
    start = list(stored) if stored is not None and len(stored) == 6 else list(IDENTITY_PARAMS)
    try:
        with engine_output(job.engine_log, f"{label} of {record.id}"):
            fitted = affine_on_grid(
                state,
                workspace,
                record,
                start,
                settings=settings_of(include, dropped, resolved),
                fit=fit,
                include=include,
                exclude=dropped,
                section_image=section_image,
                section_weights=weights,
                atlas_excluded=atlas_excluded,
            )
    except Refused:
        raise
    except Exception as exc:
        raise Refused(
            RefusalCode.FIT_FAILED,
            message=f"{record.id}: "
            + failure_message(
                f"{type(exc).__name__}: {exc}",
                job.engine_log,
                f"the {label} of {record.id} failed",
            ),
        ) from exc
    block = inputs_block(
        state,
        workspace,
        record,
        section_image=section_image,
        atlas_image=str(atlas_image),
        mask=str(mask or ops_masks.NO_MASK).strip(),
        damage=dropped,
        restrict_to=include,
        resolved=resolved,
    )
    return replace(fitted, inputs=block)
