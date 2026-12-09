"""A ``fireants_syn`` call as fit jobs: the choice, its settings, its cache key.

:class:`Choice` is what the caller named (section and atlas image,
smoothness, mask) and :meth:`Choice.settings` the engine's settings it stands
for; :func:`cache_key` names every input of a fit, so the same fit again
reuses its record; :class:`FitJob` is one fit to run and :func:`run_jobs`
prepares and runs them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.fits.deformable.building import (
    CandidateFailure,
    PreparedFit,
)
from langslice.core.fits.deformable.fields import INVERSE_ITERATIONS
from langslice.core.fits.deformable.record import DeformableRecord
from langslice.core.fits.deformable.settings import (
    CORRELATION_RADIUS_UM,
    DEFAULT_SMOOTHNESS_UM,
    DETAIL,
    TOTAL_SIGMA_FRACTION,
    FitSettings,
    neighbourhood_um_for,
)
from langslice.core.fits.deformation import DETAIL_LEVEL, FIT_LONG_EDGE, Grid, linear_key
from langslice.core.fits.frame import digest
from langslice.core.jsonable import JsonObject
from langslice.core.refusal import Refused
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.engines._fireants.engine import (
    FIREANTS_LEARNING_RATE,
    FIREANTS_VERSION,
)
from langslice.engines._fireants.fit import fit_prepared, run_or_fail
from langslice.engines._shared.stain import prepare_fit

USE_PROCESS_POOL = True


@dataclass(frozen=True)
class Choice:
    """One candidate as resolved: what the agent named, and the engine's settings."""

    fit_section: str
    fit_atlas: str
    smoothness_um: float = DEFAULT_SMOOTHNESS_UM
    mask: str = "none"

    def settings(
        self, include: tuple[str, ...], exclude: tuple[str, ...], *, brain_scale: float = 1.0
    ) -> FitSettings:
        """The engine settings; a restricted fit's neighbourhood is the default
        at the atlas's *brain_scale*
        (``core.atlas.brain_size.brain_scale``)."""
        return FitSettings(
            smoothness_um=self.smoothness_um,
            detail=DETAIL_LEVEL,
            atlas_image=self.fit_atlas,
            exclude=exclude,
            structures=include,
            neighbourhood_um=neighbourhood_um_for(brain_scale),
        )

    def echo(self) -> dict[str, Any]:
        """The choice as a deformation step and a record store it (the step's
        own field names, ``fit_section`` and ``fit_atlas``)."""
        return {
            "smoothness_um": self.smoothness_um,
            "mask": self.mask,
            "fit_section": self.fit_section,
            "fit_atlas": self.fit_atlas,
        }

    def tool_settings(self) -> dict[str, Any]:
        """The choice by the tools' names, as a fit's reply rows give it."""
        return {
            "section_image": self.fit_section,
            "atlas_image": self.fit_atlas,
            "smoothness_um": self.smoothness_um,
            "mask": self.mask,
        }


def engine_settings(settings: FitSettings, brain_scale: float = 1.0) -> dict[str, Any]:
    """The engine numbers a setting stands for, in physical units, at the
    atlas's *brain_scale* (the adult mouse's numbers times it)."""
    level = DETAIL[settings.detail]
    metric = settings.metric
    used: dict[str, Any] = {"metric": metric, "working_um": level.working_um * brain_scale}
    if metric == "local_correlation":
        used["correlation_radius_um"] = CORRELATION_RADIUS_UM * brain_scale
    if settings.section_image == "stain" and settings.stain_edges:
        used["edge_channel"] = True
    update_sigma_mm = settings.smoothness_um / 1000.0 * brain_scale
    used.update(
        smoothness_um=settings.smoothness_um * brain_scale,
        update_sigma_mm=update_sigma_mm,
        total_sigma_mm=update_sigma_mm * TOTAL_SIGMA_FRACTION,
        iterations=list(level.iterations),
    )
    if settings.labels != "none":
        used["label_map"] = settings.labels
    if settings.structures:
        used["neighbourhood_um"] = settings.neighbourhood_um
    return used


def cache_key(
    state: Stack,
    grid: Grid,
    settings: FitSettings,
    image_identity: object,
    previous_key: str | None,
    brain_scale: float = 1.0,
    mask_identity: object = None,
) -> str:
    """Every input of one fit: the same key means the same result. The atlas
    (in the placement) fixes its *brain_scale*; *mask_identity* names the
    section mask the fit was given (its file, ``None`` for no mask)."""
    return digest(
        {
            "section": grid.record.id,
            "linear": linear_key(state, grid.record),
            "grid": [FIT_LONG_EDGE, list(grid.image.size)],
            "placement": grid.placement.to_dict(),
            "image": image_identity,
            "settings": settings.to_dict(),
            "start": previous_key or "linear",
            "engine": [
                "fireants",
                FIREANTS_VERSION,
                FIREANTS_LEARNING_RATE,
                INVERSE_ITERATIONS,
                list(DETAIL[settings.detail].iterations),
            ],
            **({"section_mask": mask_identity} if mask_identity is not None else {}),
        }
    )


def provenance(
    grid: Grid,
    choice: Choice,
    include: tuple[str, ...],
    exclude: tuple[str, ...],
    start: str,
    image_identity: Any,
    linear: str,
) -> dict[str, Any]:
    return {
        "tool": "fit_deformable",
        "section_id": grid.record.id,
        "linear_handoff": grid.handoff,
        "linear_key": linear,
        "section_grid": {
            "size": list(grid.image.size),
            "long_edge": FIT_LONG_EDGE,
            "frame": "oriented rendered section, unframed; not acquisition "
            "pixels (see linear_handoff)",
        },
        "inputs": {
            **choice.echo(),
            "include": list(include),
            "exclude": list(exclude),
            "start": start,
            "image": image_identity,
        },
    }


@dataclass
class FitJob:
    """One fit to run (or a cached result) for one section and one choice."""

    grid: Grid
    choice: Choice
    settings: FitSettings
    key: str
    image_identity: JsonObject
    previous: DeformableRecord | None
    image: Image.Image
    result: DeformableRecord | CandidateFailure | None = None
    cached: bool = False
    section_weights: np.ndarray | None = None


def run_jobs(ctx: Workspace, jobs: list[FitJob]) -> None:
    """Prepare and run every job without a result, concurrently when several."""
    prepared: list[PreparedFit] = []
    waiting: list[FitJob] = []
    for job in jobs:
        if job.result is not None:
            continue
        try:
            prepared.append(
                prepare_fit(
                    job.image,
                    ctx.atlas,
                    job.grid.placement,
                    job.settings,
                    previous=job.previous,
                    section_weights=job.section_weights,
                )
            )
            waiting.append(job)
        except (Refused, *ENGINE_FAILURES) as exc:
            job.result = CandidateFailure(job.settings, f"{type(exc).__name__}: {exc}")
    if not prepared:
        return
    if USE_PROCESS_POOL and len(prepared) > 1:
        results = fit_prepared(prepared)
    else:
        results = [run_or_fail(item) for item in prepared]
    for job, result in zip(waiting, results, strict=True):
        job.result = result
