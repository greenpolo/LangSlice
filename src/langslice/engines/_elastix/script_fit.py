"""The Elastix affine fit as a script calls it: ``elastix_fit``.

``elastix_fit`` refines one section's in-plane transform against an atlas
image and writes nothing (the shared affine fit,
:func:`langslice.engines._shared.affine.affine_fit`, with Elastix's settings
and engine). :func:`plausibility_flags` names the flags of an implausible
change.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from langslice.core.fits.flags import FitFlag
from langslice.core.stack.affine import StoredAffine
from langslice.engines._elastix.engine import fit_elastix_affine
from langslice.engines._elastix.fit import FittedAffine, elastix_settings
from langslice.engines._shared.affine import GridAffine, affine_fit
from langslice.tools.changing.transforms import (
    physical_knobs,
)

if TYPE_CHECKING:
    from langslice.core.fits.deformable.building import EngineInputs
    from langslice.core.fits.deformable.settings import FitSettings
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


def elastix_fit(
    job: Job,
    workspace: Workspace,
    section: Any,
    *,
    edges: bool = True,
    parameters: Any = None,
    transform: str = "affine",
    **given: Any,
) -> GridAffine:
    """One Elastix affine of the section, written nowhere
    (``langslice.engines.elastix``): :func:`affine_fit` with Elastix's
    settings (mutual information, with *edges* the edge channel) and engine,
    *parameters* and *transform* as :func:`fit_elastix_affine` takes them;
    the other keywords are :func:`affine_fit`'s."""

    def settings_of(include: Sequence[str], exclude: Sequence[str], resolved: str) -> FitSettings:
        return elastix_settings(include, exclude, resolved, workspace.brain_scale, edges)

    return affine_fit(
        job,
        workspace,
        section,
        label="Elastix affine",
        settings_of=settings_of,
        fit=lambda prepared: fit_elastix_affine(
            cast("EngineInputs", prepared.inputs), parameters, transform
        ),
        **given,
    )
