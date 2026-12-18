"""An atlas volume averaged down to a coarser voxel, kept in the atlas disk cache."""

from __future__ import annotations

from typing import Any

import numpy as np

from langslice.core.atlas.disk_cache import cached_volume
from langslice.core.atlas.images import atlas_volume, image_token

SLAB_BLOCKS = 8


def block_factors(atlas: Any, um: float) -> list[int]:
    """Whole voxels per block along each axis closest to *um* micrometres (at
    least one).
    """
    return [max(1, round(float(um) / float(step))) for step in atlas.resolution]


def block_mean(data: np.ndarray, factors: list[int]) -> np.ndarray:
    """Mean of each whole block of *factors* voxels, a slab of blocks at a time."""
    sizes = [int(size) // k * k for size, k in zip(data.shape, factors, strict=True)]
    blocks = [size // k for size, k in zip(sizes, factors, strict=True)]
    out = np.empty(blocks, np.float32)
    for first in range(0, blocks[0], SLAB_BLOCKS):
        last = min(first + SLAB_BLOCKS, blocks[0])
        slab = np.asarray(
            data[first * factors[0] : last * factors[0], : sizes[1], : sizes[2]], np.float32
        )
        shaped = slab.reshape(
            last - first, factors[0], blocks[1], factors[1], blocks[2], factors[2]
        )
        out[first:last] = shaped.mean((1, 3, 5))
    return out


def averaged_volume(atlas: Any, image: str, factors: list[int]) -> np.ndarray:
    """The atlas image *image* averaged in blocks of *factors* voxels, kept on
    disk.
    """

    def build() -> np.ndarray:
        return block_mean(atlas_volume(atlas, image), factors)

    if image_token(atlas, image):
        return build()
    return cached_volume(atlas, f"{image}_mean{'x'.join(map(str, factors))}", build)
