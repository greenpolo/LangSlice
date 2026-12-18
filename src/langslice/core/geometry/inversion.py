"""The inverse of a displacement field, by damped fixed-point iteration on torch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from langslice.runtime.slots import gpu_turn


@dataclass(frozen=True)
class FixedPoint:
    """The inversion's iteration: at most *max_iterations* damped steps of *relaxation* each,
    stopped once the largest change of the inverse over one step is below *tolerance_px* grid
    pixels."""

    max_iterations: int = 200
    relaxation: float = 0.5
    tolerance_px: float = 1e-4


FIXED_POINT = FixedPoint()


def invert_normalized(displacement: Any, guess: Any, size: tuple[int, int]) -> Any:
    """The inverse of *displacement*, a torch ``(1, H, W, 2)`` field in
    ``grid_sample``'s normalized units (``align_corners=True``) on a grid of
    *size* ``(width, height)``, from *guess* (same shape and device)."""
    import torch
    import torch.nn.functional as F

    width, height = size
    to_px = torch.tensor(
        [max(width - 1, 1) / 2.0, max(height - 1, 1) / 2.0],
        dtype=displacement.dtype,
        device=displacement.device,
    )
    u = displacement.permute(0, 3, 1, 2)
    eye = torch.eye(2, 3, dtype=u.dtype, device=u.device)[None]
    base = F.affine_grid(eye, list(u.shape), align_corners=True)
    v = guess.clone()
    with torch.no_grad():
        for _ in range(FIXED_POINT.max_iterations):
            sampled = F.grid_sample(
                u, base + v, mode="bilinear", padding_mode="border", align_corners=True
            ).permute(0, 2, 3, 1)
            step = FIXED_POINT.relaxation * (-sampled - v)
            v = v + step
            if float((step.abs() * to_px).max()) < FIXED_POINT.tolerance_px:
                break
    return v


def invert_px(field_px: np.ndarray, guess_px: np.ndarray) -> np.ndarray:
    """The inverse of *field_px* ``(H, W, 2)`` (``(dx, dy)`` in its own grid's
    pixels) from *guess_px*, float32, computed on the GPU when torch sees one."""
    import torch

    height, width = field_px.shape[:2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale = np.array([2.0 / max(width - 1, 1), 2.0 / max(height - 1, 1)], dtype=np.float32)
    with gpu_turn(device):
        u = torch.from_numpy(np.ascontiguousarray(field_px * scale, dtype=np.float32))
        v0 = torch.from_numpy(np.ascontiguousarray(guess_px * scale, dtype=np.float32))
        inverse = invert_normalized(u[None].to(device), v0[None].to(device), (width, height))
        result = inverse[0].cpu().numpy()
    return (result / scale).astype(np.float32)
