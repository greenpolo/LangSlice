"""The atlas as a differentiable function of 3-D points (``job.atlas.sampler()``): its volumes
on one torch device, read trilinearly at points in atlas micrometres through ``grid_sample``,
so a loss on what it reads sends its gradient back to the points."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional

from langslice.core.atlas.atlas import BrainAtlas

PERCENTILE = 99.0
"""An image is divided by this percentile of its values inside the brain."""
SLAB_PLANES = 16
"""Planes of an image converted to float32 at a time, so no whole float32 copy is held besides
the sampler's own."""


@dataclass
class AtlasSample:
    """What :class:`AtlasSampler` read at points: each channel shaped as the points without
    their last axis."""

    images: dict[str, torch.Tensor]
    inside: torch.Tensor

    def __getitem__(self, image: str) -> torch.Tensor:
        """The atlas image *image* at the points."""
        return self.images[image]


class AtlasSampler:
    """The atlas's *images* (``template``, ``nissl``, ...) and ``inside`` (the brain, smoothed
    over each voxel's 3x3x3 neighbourhood) on *device*, read at points in atlas micrometres;
    ``to_grid`` ``(3, 4)`` maps atlas micrometres ``[a0, a1, a2, 1]`` to ``grid_sample``'s."""

    def __init__(self, atlas: BrainAtlas, images: Sequence[str], device: torch.device) -> None:
        self.device, self.image_names, self.shape = device, tuple(images), atlas.shape
        inside = atlas.annotation != 0
        count = len(self.image_names)
        self._volumes = torch.empty((1, count + 1, *self.shape), dtype=torch.float32, device=device)
        for at, name in enumerate(self.image_names):
            volume = atlas.image(name)
            for start in range(0, self.shape[0], SLAB_PLANES):
                slab = np.array(volume[start : start + SLAB_PLANES], dtype=np.float32)
                self._volumes[0, at, start : start + SLAB_PLANES] = torch.from_numpy(slab)
            self._volumes[0, at] /= _scale(volume, inside)
        self._volumes[0, count] = torch.from_numpy(inside).to(device)
        outline = self._volumes[:, count : count + 1]
        self._volumes[:, count] = functional.avg_pool3d(outline, 3, 1, 1, count_include_pad=False)[
            :, 0
        ]
        span = 2.0 / (np.asarray(self.shape, dtype=np.float64) - 1.0)
        affine = np.zeros((3, 4))
        affine[[0, 1, 2], [0, 1, 2]] = span / np.asarray(atlas.resolution, dtype=np.float64)
        affine[:, 3] = -1.0
        self.to_grid = torch.as_tensor(affine[::-1].copy(), dtype=torch.float32, device=device)

    def __repr__(self) -> str:
        return (
            f"AtlasSampler({', '.join(self.image_names) or 'no images'}; {self.shape} voxels "
            f"on {self.device})"
        )

    def __call__(self, points_um: torch.Tensor) -> AtlasSample:
        """Read the atlas at *points_um* (``(..., 3)``, atlas micrometres)."""
        to_grid = self.to_grid.to(points_um.dtype)
        grid = points_um.to(self.device) @ to_grid[:, :3].T + to_grid[:, 3]
        read = functional.grid_sample(
            self._volumes,
            grid.reshape(1, -1, 1, 1, 3),
            mode="bilinear",
            align_corners=True,
            padding_mode="zeros",
        ).reshape(self._volumes.shape[1], *grid.shape[:-1])
        images = {name: read[i] for i, name in enumerate(self.image_names)}
        return AtlasSample(images, read[len(self.image_names)])


def _scale(volume: np.ndarray, inside: np.ndarray) -> float:
    """The image's :data:`PERCENTILE` over the voxels *inside* marks (1 when none)."""
    values = volume[inside]
    if values.size == 0:
        return 1.0
    step = max(1, values.size // 1_000_000)
    top = float(np.percentile(np.asarray(values[::step], dtype=np.float32), PERCENTILE))
    return top if top > 0 else 1.0
