"""Atlas planes in torch: :meth:`AtlasPlanes.pixel_to_um` with gradients.

:func:`plane_to_um` gives the same 3x3 map from a plane's native pixels
``[x, y, 1]`` to atlas micrometres as
:meth:`langslice.core.atlas.planes.AtlasPlanes.pixel_to_um`, built from torch
tensors of positions and cutting angles, so a loss on atlas samples sends its
gradient back to where each section is cut. The construction is that module's
own (the plane through ``position_mm / resolution`` on the normal axis, pitch
about the plane's column axis, then yaw about its row axis); the tests hold
the two equal.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from langslice.core.atlas.planes import plane_axes
from langslice.core.space import Plane, atlas_space_context, shown_transposed


@dataclass(frozen=True)
class PlaneFrame:
    """What :func:`plane_to_um` needs of an atlas and its slicing plane.

    ``normal``, ``row`` and ``col`` are the atlas array axes of the plane's
    normal, rows and columns; ``shape`` and ``resolution_um`` the volume's;
    ``transposed`` whether the native grid is shown with rows and columns
    swapped.
    """

    normal: int
    row: int
    col: int
    shape: tuple[int, int, int]
    resolution_um: tuple[float, float, float]
    transposed: bool

    @classmethod
    def of(cls, atlas: Any, plane: Plane) -> PlaneFrame:
        """The frame of *atlas* (a BrainGlobe atlas) cut along *plane*."""
        context = atlas_space_context(atlas)
        normal, row, col = plane_axes(atlas, plane)
        return cls(
            normal,
            row,
            col,
            context.shape,
            context.resolution_um,
            shown_transposed(plane),
        )


def _turn(axis: int, angle: torch.Tensor) -> torch.Tensor:
    """``(..., 3, 3)``: right-handed rotations by *angle* (radians) about
    atlas array axis *axis*."""
    c, s = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    rows = {
        0: ((one, zero, zero), (zero, c, -s), (zero, s, c)),
        1: ((c, zero, s), (zero, one, zero), (-s, zero, c)),
        2: ((c, -s, zero), (s, c, zero), (zero, zero, one)),
    }[axis]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


@functools.lru_cache(maxsize=64)
def _frame_constants(
    frame: PlaneFrame, dtype: torch.dtype, device: torch.device
) -> tuple[Any, ...]:
    """The tensors :func:`plane_to_um` builds from *frame* alone, made once per
    frame, dtype and device: a new tensor on a GPU per call copies from the host
    and waits for the work already queued there."""
    resolution = torch.tensor(frame.resolution_um, dtype=dtype, device=device)
    res_mm = resolution / 1000.0
    unit = torch.eye(3, dtype=dtype, device=device)
    height, width = frame.shape[frame.row], frame.shape[frame.col]
    centre = unit[frame.row] * (height - 1) / 2.0 + unit[frame.col] * (width - 1) / 2.0
    return resolution, res_mm, unit, centre, unit[frame.normal] / res_mm[frame.normal]


def plane_to_um(
    frame: PlaneFrame, position_mm: torch.Tensor, pitch_deg: torch.Tensor, yaw_deg: torch.Tensor
) -> torch.Tensor:
    """``(*batch, 3, 3)``: each plane's native pixel ``[x, y, 1]`` to its point
    in atlas micrometres (atlas axis order), as ``AtlasPlanes.pixel_to_um``.
    The three tensors broadcast against each other."""
    position_mm, pitch_deg, yaw_deg = torch.broadcast_tensors(position_mm, pitch_deg, yaw_deg)
    resolution, res_mm, unit, centre, normal_step = _frame_constants(
        frame, position_mm.dtype, position_mm.device
    )
    rotation = _turn(frame.row, torch.deg2rad(yaw_deg)) @ _turn(frame.col, torch.deg2rad(pitch_deg))
    step_row = (rotation @ unit[frame.row]) * res_mm[frame.row] / res_mm
    step_col = (rotation @ unit[frame.col]) * res_mm[frame.col] / res_mm
    height, width = frame.shape[frame.row], frame.shape[frame.col]
    middle = centre + normal_step * position_mm[..., None]
    origin = middle - (height - 1) / 2.0 * step_row - (width - 1) / 2.0 * step_col
    down, across = (step_col, step_row) if frame.transposed else (step_row, step_col)
    to_index = torch.stack([across, down, origin], dim=-1)
    return resolution[:, None] * to_index


def as_tensor(values: Any, device: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """*values* as a tensor on *device*."""
    return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)
