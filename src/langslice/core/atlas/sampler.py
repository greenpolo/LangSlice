"""The atlas as a differentiable function of 3-D points: ``job.atlas.sampler()``.

:class:`AtlasSampler` holds the atlas's volumes on one torch device and reads them at any tensor
of points in atlas micrometres (trilinear, through ``grid_sample``), so a loss on what it reads
sends its gradient back to the points and to whatever placed them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from langslice.core.atlas.atlas import BrainAtlas, atlas_volume

PERCENTILE = 99.0
"""An image is divided by this percentile of its values inside the brain."""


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
    over each voxel's 3x3x3 neighbourhood) on *device*, read at points in atlas micrometres."""

    def __init__(self, atlas: BrainAtlas, images: Sequence[str], device: torch.device) -> None:
        self.device = device
        self.resolution_um = atlas.resolution
        self.image_names = tuple(images)
        self.shape = atlas.shape
        inside = atlas.annotation != 0
        count = len(self.image_names)
        self._volumes = torch.empty((1, count + 1, *self.shape), dtype=torch.float32, device=device)
        for at, name in enumerate(self.image_names):
            volume = atlas_volume(atlas, name)
            held = torch.from_numpy(np.array(volume, dtype=np.float32)).to(device)
            self._volumes[0, at] = held / _scale(volume, inside)
        self._volumes[0, count] = torch.from_numpy(inside).to(device)
        outline = self._volumes[:, count : count + 1]
        self._volumes[:, count] = F.avg_pool3d(outline, 3, 1, 1, count_include_pad=False)[:, 0]
        self.to_grid = self._to_grid()

    def __repr__(self) -> str:
        return (
            f"AtlasSampler({', '.join(self.image_names) or 'no images'}; {self.shape} voxels "
            f"on {self.device})"
        )

    def _to_grid(self) -> torch.Tensor:
        """``(3, 4)``: atlas micrometres ``[a0, a1, a2, 1]`` to ``grid_sample`` coordinates."""
        resolution = np.asarray(self.resolution_um, dtype=np.float64)
        span = 2.0 / (np.asarray(self.shape, dtype=np.float64) - 1.0)
        affine = np.zeros((3, 4))
        affine[[0, 1, 2], [0, 1, 2]] = span / resolution
        affine[:, 3] = -1.0
        return torch.as_tensor(affine[::-1].copy(), dtype=torch.float32, device=self.device)

    def __call__(self, points_um: torch.Tensor) -> AtlasSample:
        """Read the atlas at *points_um* (``(..., 3)``, atlas micrometres)."""
        to_grid = self.to_grid.to(points_um.dtype)
        return self.at_grid(points_um.to(self.device) @ to_grid[:, :3].T + to_grid[:, 3])

    def at_grid(self, grid: torch.Tensor) -> AtlasSample:
        """Read the atlas at *grid* ``(..., 3)``, points already mapped by :attr:`to_grid` (a
        caller moving many points by one affine folds this map into its own)."""
        shape = grid.shape[:-1]
        flat = grid.reshape(1, -1, 1, 1, 3)
        read = F.grid_sample(
            self._volumes, flat, mode="bilinear", align_corners=True, padding_mode="zeros"
        ).reshape(self._volumes.shape[1], *shape)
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
