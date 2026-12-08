"""Pieces for fitting a whole stack at once in torch; ``langslice.stackfit``.

The engines fit one section at one plane. A stack fit moves every section's
position, the stack's cutting angles and every in-plane map together, against
the 3-D atlas: :class:`AtlasSampler` reads the atlas at any points with
gradients (``job.atlas.sampler(...)``), :class:`StackImages` holds the
sections as tensors with their unobserved edges marked,
:class:`StackPlacement` is the stack's placement as parameters,
:class:`WarpField` a smooth warp per section, and :mod:`.losses` the terms a
loss is built from. The loss, its weights and the loop are the script's; the
results are proposals for ``job.write``.
"""

from langslice.plugins.stackfit import losses
from langslice.plugins.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.plugins.stackfit.images import StackImages
from langslice.plugins.stackfit.model import StackPlacement
from langslice.plugins.stackfit.sampler import AtlasSample, AtlasSampler
from langslice.plugins.stackfit.warp import WarpField, warp_proposals

__all__ = [
    "AtlasSample",
    "AtlasSampler",
    "PlaneFrame",
    "StackImages",
    "StackPlacement",
    "WarpField",
    "losses",
    "plane_to_um",
    "warp_proposals",
]
