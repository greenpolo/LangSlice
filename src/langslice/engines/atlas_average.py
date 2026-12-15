"""Read an atlas image as STalign's and emlddmm's 3-D fits take it: at 50 um."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from langslice.core.atlas.averaged import averaged_volume, block_factors
from langslice.core.atlas.load import load_atlas

ATLAS_UM = 50.0


@dataclass(frozen=True)
class AveragedImage:
    """An atlas image averaged down to :data:`ATLAS_UM`.

    *axes* is the centre of each averaged voxel along each axis, *centre* the centre of the
    full-resolution volume and *resolution* its voxel size per axis, all in atlas um.
    """

    image: np.ndarray
    axes: list[np.ndarray]
    centre: np.ndarray
    resolution: np.ndarray


def averaged_image(atlas: str, image: str) -> AveragedImage:
    """Read one image of an atlas (``template``, one of its images or ``nissl``) at
    :data:`ATLAS_UM`.

    Blocks of whole voxels are averaged; a partial block at an axis's far edge is dropped.
    """
    source = load_atlas(atlas)
    steps = [float(step) for step in source.resolution]
    factors = block_factors(source, ATLAS_UM)
    shape = np.asarray(source.annotation.shape, np.float64)
    kept = averaged_volume(source, image, factors)
    axes = [
        (np.arange(n) * k + (k - 1) / 2.0) * step
        for n, k, step in zip(kept.shape, factors, steps, strict=True)
    ]
    resolution = np.asarray(steps, np.float64)
    return AveragedImage(kept, axes, (shape - 1) / 2.0 * resolution, resolution)
