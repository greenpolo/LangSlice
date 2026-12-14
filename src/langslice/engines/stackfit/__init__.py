"""Pieces for fitting a whole stack at once in torch; ``langslice.engines.stackfit``.

The engines fit one section at one plane. A stack fit moves every section's
position, the stack's cutting angles and every in-plane map together, against
the 3-D atlas: :class:`AtlasSampler` reads the atlas at any points with
gradients (``job.atlas.sampler(...)``), :class:`StackImages` holds the
sections as tensors with their unobserved edges marked,
:class:`StackPlacement` is the stack's placement as parameters,
:class:`WarpField` a smooth warp per section, :class:`VelocityWarp` a warp
that cannot fold (LDDMM: the flow of smooth velocity fields, per section in
its plane or one 3-D warp for the stack), :func:`sort_pixels` the sorting of
a section's pixels into those the atlas explains, background and artifact
(STalign's and emlddmm's EM step, a weight for any loss), and :mod:`.losses`
the terms a loss is built from. :func:`fit_at_planes` fits every section at many
candidate planes at once, :func:`search_depths` and :func:`search_angles`
find depths (and angles) with it, :func:`ordered_choice` picks one candidate per
section in cutting order, and :func:`refine_stack` refines the stack's angles,
size, depths and in-plane maps together from one placement. The loss, its
weights and the loop are the script's; the results are proposals for
``job.write``.
"""

from __future__ import annotations

from langslice.engines.stackfit import losses
from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.engines.stackfit.images import StackImages
from langslice.engines.stackfit.model import StackPlacement
from langslice.engines.stackfit.refine import (
    HOLDABLE,
    REFINE,
    RefineSettings,
    StackRefinement,
    refine_stack,
)
from langslice.engines.stackfit.search import (
    DEPTH_SEARCH,
    SEARCH,
    AngleSearch,
    CandidateFits,
    DepthSearch,
    DepthSearchSettings,
    OrderedPool,
    PairImages,
    SearchSettings,
    Tie,
    default_loss,
    fit_at_planes,
    ordered_choice,
    ordered_cost,
    ordered_pool,
    ordered_slack,
    search_angles,
    search_depths,
)
from langslice.engines.stackfit.sorting import PixelSorting, border_brightness, sort_pixels
from langslice.engines.stackfit.velocity import VelocityWarp
from langslice.engines.stackfit.warp import WarpField, warp_proposals
from langslice.library.sampler import AtlasSample, AtlasSampler

__all__ = [
    "AngleSearch",
    "AtlasSample",
    "AtlasSampler",
    "CandidateFits",
    "DEPTH_SEARCH",
    "DepthSearch",
    "DepthSearchSettings",
    "HOLDABLE",
    "REFINE",
    "RefineSettings",
    "OrderedPool",
    "SEARCH",
    "SearchSettings",
    "PairImages",
    "PixelSorting",
    "PlaneFrame",
    "StackImages",
    "StackPlacement",
    "StackRefinement",
    "Tie",
    "VelocityWarp",
    "WarpField",
    "border_brightness",
    "default_loss",
    "fit_at_planes",
    "ordered_choice",
    "ordered_cost",
    "ordered_pool",
    "ordered_slack",
    "search_angles",
    "search_depths",
    "sort_pixels",
    "losses",
    "plane_to_um",
    "refine_stack",
    "warp_proposals",
]
