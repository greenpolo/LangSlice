"""What the Elastix affine fits with and what a proposal reports from it.

:func:`elastix_settings` is the stain-fit inputs the Elastix affine reads;
:class:`FittedAffine` what a proposal holds and reports from a fit. The fit
on the grid is :func:`langslice.engines._shared.affine.affine_on_grid`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from langslice.core.fits.deformable.settings import FitSettings, neighbourhood_um_for
from langslice.core.jsonable import JsonObject
from langslice.core.stack.affine import Calibration, PhysicalAffine

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FittedAffine:
    """One positioned section's Elastix affine (:func:`fit_elastix`).

    The proposal and the stored transform are both made from it; the
    numbers stay on the section's working frame.
    """

    position_mm: float
    params: tuple[float, ...]
    physical: PhysicalAffine
    mirrored: bool
    calibration: Calibration
    regions: JsonObject | None = None


ELASTIX_ATLAS_IMAGE = "nissl"


ELASTIX_DETAIL = "standard"


def elastix_settings(
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    atlas_image: str = ELASTIX_ATLAS_IMAGE,
    brain_scale: float = 1.0,
    edges: bool = True,
) -> FitSettings:
    """The deformable package's stain-fit inputs the Elastix affine reads.

    The section image (default ``preprocessed``) against *atlas_image* (one of the
    atlas's images, :func:`langslice.core.atlas.images.atlas_images`; default
    :data:`ELASTIX_ATLAS_IMAGE`),
    mutual information plus, with *edges*, the edge channel (the Elastix stain
    fit's own pairing). *include* becomes the restricted ``structures`` (the regions
    plus 300 um times the atlas's *brain_scale*), *exclude* the excluded
    regions; one-sided entries such as ``"CTX:left"`` resolve as in every
    deformable fit.
    """
    return FitSettings(
        engine="elastix",
        detail=ELASTIX_DETAIL,
        atlas_image=atlas_image,
        section_image="stain",
        stain_metric="mutual_information",
        stain_edges=bool(edges),
        exclude=tuple(exclude),
        structures=tuple(include),
        neighbourhood_um=neighbourhood_um_for(brain_scale),
    )
