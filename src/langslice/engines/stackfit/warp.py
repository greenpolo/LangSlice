"""A smooth in-plane warp per section, as torch parameters: :class:`WarpField`.

A coarse grid of displacements per section, in native atlas pixels,
interpolated bicubically onto the stack's image grid and added to the
section's linear map. Its ``smoothness`` term penalises the grid's first and
second differences; :func:`~langslice.engines.stackfit.losses.folds` keeps it
from folding.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from langslice.core.geometry.image import Image
from langslice.job.registration import Registration
from langslice.job.section import Section


class WarpField:
    """``(n, 2, rows, cols)`` displacements in native atlas pixels, zero to
    start.

    Parameters
    ----------
    sections
        How many sections (the stack's size).
    grid
        ``(rows, cols)`` of the coarse grid.
    """

    def __init__(self, sections: int, grid: tuple[int, int] = (8, 8), *, device: Any = "cpu"):
        self.grid = torch.nn.Parameter(torch.zeros((sections, 2, *grid), device=device))

    def parameters(self) -> list[torch.nn.Parameter]:
        """The grid, for ``torch.optim.Adam(warp.parameters())``."""
        return [self.grid]

    def displacement(self, size: tuple[int, int]) -> torch.Tensor:
        dense = F.interpolate(self.grid, size=size, mode="bicubic", align_corners=True)
        return dense.permute(0, 2, 3, 1)

    def native(self, linear_native: torch.Tensor) -> torch.Tensor:
        size = (int(linear_native.shape[1]), int(linear_native.shape[2]))
        return linear_native + self.displacement(size)

    def smoothness(self) -> torch.Tensor:
        across = self.grid[..., 1:] - self.grid[..., :-1]
        down = self.grid[..., 1:, :] - self.grid[..., :-1, :]
        bend = (across[..., 1:] - across[..., :-1]).square().mean(dim=(1, 2, 3))
        bend = bend + (down[..., 1:, :] - down[..., :-1, :]).square().mean(dim=(1, 2, 3))
        return across.square().mean(dim=(1, 2, 3)) + down.square().mean(dim=(1, 2, 3)) + bend


def warp_registrations(
    sections: Sequence[Section],
    rasters: Sequence[Image],
    native: torch.Tensor,
    *,
    note: str = "stack warp",
) -> list[Registration]:
    """Each section's deformation registration: *native* ``(n, H, W, 2)`` (the
    padded stack grid, native atlas pixels) cut to the section's raster and
    made from that raster's pixels. The sections hold the placement the
    warp was fitted on (write the placement first).
    """
    held = native.detach().cpu().numpy().astype(np.float64)
    made: list[Registration] = []
    for section, raster, values in zip(sections, rasters, held, strict=True):
        h, w = int(raster.array.shape[0]), int(raster.array.shape[1])
        made.append(section.deformation_from(values[:h, :w], from_grid=raster, note=note))
    return made
