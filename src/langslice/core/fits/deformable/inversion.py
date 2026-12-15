"""The inverse of a displacement field, by damped fixed-point iteration on torch.

A field ``u`` (pixels of its own grid) has the inverse ``v`` with
``v(q) = -u(q + v(q))``. Each iteration samples ``u`` at ``q + v`` bilinearly,
the border value extended past the edge, and moves ``v`` part of the way to
``-u(q + v)``; it stops once no pixel moves by more than the tolerance. Every
inversion in LangSlice is this one: the record of a map made elsewhere, a
tapered engine step (:mod:`~langslice.core.fits.deformable.building`) and
FireANTs' field (:mod:`langslice.engines._fireants.engine`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from langslice.runtime.slots import gpu_turn

INVERSE_MAX_ITERATIONS = 200
INVERSE_RELAXATION = 0.5
INVERSE_TOLERANCE_PX = 1e-4
"""The fixed point's settings: at most :data:`INVERSE_MAX_ITERATIONS` damped
steps of :data:`INVERSE_RELAXATION` each, stopped once the largest change of
the inverse over one step is below :data:`INVERSE_TOLERANCE_PX` grid pixels."""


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
    tolerance = INVERSE_TOLERANCE_PX
    u = displacement.permute(0, 3, 1, 2)
    eye = torch.eye(2, 3, dtype=u.dtype, device=u.device)[None]
    base = F.affine_grid(eye, list(u.shape), align_corners=True)
    v = guess.clone()
    with torch.no_grad():
        for _ in range(INVERSE_MAX_ITERATIONS):
            sampled = F.grid_sample(
                u, base + v, mode="bilinear", padding_mode="border", align_corners=True
            ).permute(0, 2, 3, 1)
            step = INVERSE_RELAXATION * (-sampled - v)
            v = v + step
            if float((step.abs() * to_px).max()) < tolerance:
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
