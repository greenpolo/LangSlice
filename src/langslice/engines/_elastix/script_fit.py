"""The Elastix affine fit as a script calls it: ``elastix_fit``.

``elastix_fit`` refines one section's in-plane transform against an atlas
image and writes nothing. :func:`plausibility_flags` names the flags of an
implausible change; :func:`trial_placement` is the job state moved to a candidate plane.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from langslice.core.atlas.images import resolve_image
from langslice.core.fits.engine_log import engine_output, failure_message
from langslice.core.fits.flags import FitFlag
from langslice.core.geometry.affine import IDENTITY_PARAMS
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.sections.damage import exclusions
from langslice.core.stack.affine import StoredAffine
from langslice.engines._elastix.fit import ElastixFit, FittedAffine, affine_on_grid
from langslice.engines._shared.inputs import inputs_block
from langslice.engines._shared.regions import region_entries
from langslice.tools.changing import masks as ops_masks
from langslice.tools.changing.images import check_image
from langslice.tools.changing.transforms import (
    physical_knobs,
)
from langslice.tools.refusal import (
    named_section,
)

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


logger = logging.getLogger(__name__)


SCALE_CHANGE_LIMITS = (0.8, 1.25)
SHEAR_CHANGE_LIMIT = 0.15
ANISOTROPY_LIMIT = 1.25


def plausibility_flags(previous: StoredAffine | None, fit: FittedAffine) -> list[dict[str, Any]]:
    """An affine fit's implausible changes from the section's *previous*
    transform (none: the identity), as the deformable fits' flags are given:
    ``SCALE_CHANGED`` (``scale``, ``previous``, ``limits`` per axis ratio),
    ``SHEAR`` (``shear``, ``previous``, ``limit`` on the change) and
    ``ANISOTROPIC`` (``scale``, ``limit``: one axis scaled more than
    :data:`ANISOTROPY_LIMIT` times the other, a fit that collapsed onto the
    wrong anatomy more often than a section squashed in cutting)."""
    before = physical_knobs(previous)
    after = fit.physical
    scale = [float(value or 1.0) for value in (after.scale_x, after.scale_y)]
    held = [float(value or 1.0) for value in (before.scale_x, before.scale_y)]
    low, high = SCALE_CHANGE_LIMITS
    flags: list[dict[str, Any]] = []
    if any(not low <= new / old <= high for new, old in zip(scale, held, strict=True) if old):
        flags.append(
            {
                "code": FitFlag.SCALE_CHANGED,
                "scale": [round(v, 3) for v in scale],
                "previous": [round(v, 3) for v in held],
                "limits": [low, high],
            }
        )
    if min(scale) > 0 and max(scale) / min(scale) > ANISOTROPY_LIMIT:
        flags.append(
            {
                "code": FitFlag.ANISOTROPIC,
                "scale": [round(v, 3) for v in scale],
                "limit": ANISOTROPY_LIMIT,
            }
        )
    shear, was = float(after.shear or 0.0), float(before.shear or 0.0)
    if abs(shear - was) > SHEAR_CHANGE_LIMIT:
        flags.append(
            {
                "code": FitFlag.SHEAR,
                "shear": round(shear, 3),
                "previous": round(was, 3),
                "limit": SHEAR_CHANGE_LIMIT,
            }
        )
    return flags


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


def elastix_fit(
    job: Job,
    workspace: Workspace,
    section: Any,
    *,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    atlas_image: str = "nissl",
    mask: str = "none",
    marked: bool = True,
    section_image: str = "preprocessed",
    edges: bool = True,
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    weights: Any = None,
    atlas_excluded: Any = None,
) -> ElastixFit:
    """One Elastix affine of the section from its current linear placement
    (a deformation it holds is left out: writing the transform clears it),
    written nowhere (``langslice.engines.elastix``), or with *position_mm*
    and *angles* ``(pitch_deg, yaw_deg)`` (None: the section's own) at a
    candidate plane, its in-plane start the section's current transform:
    :class:`langslice.engines._elastix.fit.ElastixFit` (``params``, the six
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
        with engine_output(job.engine_log, f"Elastix affine of {record.id}"):
            fit = affine_on_grid(
                state,
                workspace,
                record,
                start,
                include=include,
                exclude=dropped,
                atlas_image=resolved,
                section_image=section_image,
                edges=edges,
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
                f"the Elastix affine of {record.id} failed",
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
    return replace(fit, inputs=block)
