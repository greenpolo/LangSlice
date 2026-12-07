"""The atlas side of a fit: which picture of the atlas plane, and which regions count.

Every atlas image is first built on the native plane grid
(:meth:`langslice.core.fits.deformable.geometry.Placement.on`: the plane at
the placement's position, plane and cutting angles), with excluded regions
blanked to background there, and only then
placed on the section's working grid through the linear placement. Blanking
before placement is what makes exclusion work the same for every image kind:
an excluded region's Nissl or template texture is gone, not just its lines.

The grayscale images are the atlas's own (:mod:`langslice.core.atlas.images`:
its ``template`` and any additional references BrainGlobe ships); the
borders come from its annotation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

from langslice.core.atlas.borders import (
    placed_border_coverage,
)
from langslice.core.atlas.levels import MODEL_DEPTH, labels_at
from langslice.core.fits.deformable.geometry import Placement, warp_affine
from langslice.core.fits.deformable.settings import BORDER_IMAGES

INTENSITY_PERCENTILE = 99.5


def normalize_intensity(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] by a high percentile inside *region* (zero stays zero)."""
    values = image[region & (image > 0)]
    top = float(np.percentile(values, INTENSITY_PERCENTILE)) if values.size else 0.0
    if top <= 0:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip(image / top, 0.0, 1.0).astype(np.float32)


def soft_lines(lines: np.ndarray, sigma_px: float) -> np.ndarray:
    """A one-pixel line mask as a Gaussian ridge, exp(-d^2 / 2 sigma^2) of distance.

    Both the model's lines and the atlas borders go through this same profile,
    so a fit compares like with like; *sigma_px* sets the capture range.
    """
    mask = np.asarray(lines, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32)
    distance = ndi.distance_transform_edt(~mask)
    return np.exp(-0.5 * (np.asarray(distance) / max(sigma_px, 1e-6)) ** 2).astype(np.float32)


BORDER_SUPERSAMPLE = 2
BORDER_COVERAGE_THRESHOLD = 0.25


def placed_atlas_image(
    kind: str,
    labels: np.ndarray,
    atlas: Any,
    placement: Placement,
    atlas_to_working: np.ndarray,
    working_size: tuple[int, int],
    excluded: np.ndarray | None,
    *,
    softening_px: float,
) -> np.ndarray:
    """The moving image on the working grid, excluded regions blanked first.

    *excluded* is the native-plane mask of excluded pixels (a one-sided
    exclusion covers one half of its region), or None.
    """
    keep = ~excluded if excluded is not None else np.ones(labels.shape, bool)
    if kind in BORDER_IMAGES:
        source = labels_at(labels, atlas, MODEL_DEPTH) if kind == "borders_merged" else labels
        source = np.where(keep, source, 0)
        coverage = placed_border_coverage(
            source,
            atlas_to_working,
            working_size,
            width_px=1.0,
            supersample=BORDER_SUPERSAMPLE,
        )
        return soft_lines(coverage >= BORDER_COVERAGE_THRESHOLD, softening_px)
    native = placement.on(atlas).sample(kind)
    native = normalize_intensity(native, (labels > 0) & keep)
    native = np.where(keep, native, 0.0).astype(np.float32)
    return warp_affine(native, atlas_to_working, working_size)
