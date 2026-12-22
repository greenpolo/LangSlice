"""Read an atlas image as STalign's and emlddmm's 3-D fits take it: at 50 um."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from langslice.core.atlas.averaged import averaged_volume, block_factors, block_mean
from langslice.core.refusal import RefusalCode, RefusedError

ATLAS_UM = 50.0


@dataclass(frozen=True)
class AveragedImage:
    """An atlas image averaged down to :data:`ATLAS_UM`.

    *axes* is the centre of each averaged voxel along each axis and *centre* the centre of the
    full-resolution volume, both in atlas um.
    """

    image: np.ndarray
    axes: list[np.ndarray]
    centre: np.ndarray


def averaged_image(source: Any, image: Any) -> AveragedImage:
    """Read one image of the atlas object *source* (``ctx.atlas.held``: its ``template``,
    another of its images, one added with ``add_image``, or ``nissl``), or a volume of your own on
    the atlas grid (``BAD_ARGUMENT`` for another shape), at :data:`ATLAS_UM`.

    Blocks of whole voxels are averaged; a partial block at an axis's far edge is dropped.
    """
    steps = [float(step) for step in source.resolution]
    factors = block_factors(source, ATLAS_UM)
    shape = np.asarray(source.annotation.shape, np.float64)
    if isinstance(image, str):
        kept = averaged_volume(source, image, factors)
    else:
        given = np.asarray(image, dtype=np.float32)
        wanted = tuple(source.annotation.shape)
        if given.shape != wanted:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"an atlas volume of your own is the atlas's shape {wanted}; got {given.shape}",
            )
        kept = block_mean(given, factors)
    axes = [
        (np.arange(n) * k + (k - 1) / 2.0) * step
        for n, k, step in zip(kept.shape, factors, steps, strict=True)
    ]
    resolution = np.asarray(steps, np.float64)
    return AveragedImage(kept, axes, (shape - 1) / 2.0 * resolution)
