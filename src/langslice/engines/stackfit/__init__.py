"""Pieces for fitting a whole stack at once in torch; ``langslice.engines.stackfit``.

The engines fit one section at one plane. A stack fit moves every section's
position, the stack's cutting angles and every in-plane map together, against
the 3-D atlas, with ``job.atlas.sampler(...)`` reading the atlas at any points
with gradients. The loss, its weights and the loop are the script's; the
results are registrations for ``job.write``.
"""

from __future__ import annotations

from langslice.core.atlas.sampler import AtlasSample, AtlasSampler
from langslice.engines.stackfit import losses
from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.engines.stackfit.images import StackImages
from langslice.engines.stackfit.mixture import MixtureWeights, border_intensity, mixture_weights
from langslice.engines.stackfit.model import StackPlacement
from langslice.engines.stackfit.refine import (
    HOLDABLE,
    REFINE,
    RefineSettings,
    StackRefinement,
    refine_stack,
)
from langslice.engines.stackfit.search import (
    SEARCH,
    CandidateFits,
    PairImages,
    SearchSettings,
    default_metric,
    fit_at_planes,
)
from langslice.engines.stackfit.velocity import VelocityField, VelocityTransform
from langslice.engines.stackfit.warp import WarpField, warp_registrations

__all__ = [
    "AtlasSample",
    "AtlasSampler",
    "CandidateFits",
    "HOLDABLE",
    "REFINE",
    "RefineSettings",
    "SEARCH",
    "SearchSettings",
    "PairImages",
    "MixtureWeights",
    "PlaneFrame",
    "StackImages",
    "StackPlacement",
    "StackRefinement",
    "VelocityField",
    "VelocityTransform",
    "WarpField",
    "border_intensity",
    "default_metric",
    "fit_at_planes",
    "mixture_weights",
    "losses",
    "plane_to_um",
    "refine_stack",
    "warp_registrations",
]
