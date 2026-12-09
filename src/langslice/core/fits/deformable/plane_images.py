"""The atlas side of a fit: which picture of the atlas plane, and which regions count.

Every atlas image is first built on the native plane grid (the plane at the
placement's position, plane and cutting angles,
:meth:`langslice.core.fits.deformable.geometry.Placement.on`), with excluded
regions blanked to background there, and only then placed on the section's
working grid through the linear placement. Blanking before placement is what
makes exclusion work the same for every image kind: an excluded region's
Nissl or template texture is gone, not just its outline.

The images are the atlas's own (:mod:`langslice.core.atlas.images`: its
``template`` and any additional references BrainGlobe ships).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from langslice.core.fits.deformable.geometry import warp_affine

INTENSITY_PERCENTILE = 99.5


def normalize_intensity(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] by a high percentile inside *region* (zero stays zero)."""
    values = image[region & (image > 0)]
    top = float(np.percentile(values, INTENSITY_PERCENTILE)) if values.size else 0.0
    if top <= 0:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip(image / top, 0.0, 1.0).astype(np.float32)


def placed_atlas_image(
    kind: str,
    labels: np.ndarray,
    plane: Any,
    atlas_to_working: np.ndarray,
    working_size: tuple[int, int],
    excluded: np.ndarray | None,
) -> np.ndarray:
    """The moving image on the working grid, excluded regions blanked first.

    *plane* is the placed atlas plane (``Placement.on(atlas)``), *labels* its
    annotation on the native grid; *excluded* is the native-plane mask of
    excluded pixels (a one-sided exclusion covers one half of its region), or
    None.
    """
    keep = ~excluded if excluded is not None else np.ones(labels.shape, bool)
    native = plane.sample(kind)
    native = normalize_intensity(native, (labels > 0) & keep)
    native = np.where(keep, native, 0.0).astype(np.float32)
    return warp_affine(native, atlas_to_working, working_size)
