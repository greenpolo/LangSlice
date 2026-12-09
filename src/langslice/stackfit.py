"""Fitting a whole stack at once in torch: :mod:`langslice.plugins.stackfit`."""

from langslice.plugins.stackfit import (
    AtlasSample,
    AtlasSampler,
    PlaneFrame,
    StackImages,
    StackPlacement,
    WarpField,
    losses,
    plane_to_um,
    warp_proposals,
)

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
