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
    pixels. Pixels that no longer change are set aside every *settle_every* steps."""

    max_iterations: int = 200
    relaxation: float = 0.5
    tolerance_px: float = 1e-4
    settle_every: int = 10


FIXED_POINT = FixedPoint()


def invert_normalized(displacement: Any, guess: Any, size: tuple[int, int]) -> Any:
    """The inverse of *displacement*, a torch ``(1, H, W, 2)`` field in
    ``grid_sample``'s normalized units (``align_corners=True``) on a grid of
    *size* ``(width, height)``, from *guess* (same shape and device).

    A pixel's inverse depends on no other pixel's, so one that a step leaves as it was keeps that
    value to the end: every :attr:`FixedPoint.settle_every` steps the settled pixels are set aside
    and the iteration goes on with the rest. Where the field folds, a few pixels never settle and
    the iteration runs to its last step for them alone. (A settled pixel's step may still be a
    little over the tolerance, too small to change its value; the iteration then runs to its last
    step, as it would with every pixel in it.)
    """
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
    inverse = guess.reshape(-1, 2).clone()
    with torch.no_grad():
        base = F.affine_grid(eye, list(u.shape), align_corners=True).reshape(-1, 2)
        v, moving = inverse, None
        settled = True
        for count in range(1, FIXED_POINT.max_iterations + 1):
            step = FIXED_POINT.relaxation * (-_read(u, base + v) - v)
            before, v = v, v + step
            step_px = (step.abs() * to_px).amax(dim=1)
            if float(step_px.max()) < FIXED_POINT.tolerance_px and settled:
                break
            if count % FIXED_POINT.settle_every:
                continue
            unsettled = (v != before).any(dim=1)
            if int(unsettled.sum()) in (0, len(v)):
                continue
            settled = settled and float(step_px[~unsettled].max()) < FIXED_POINT.tolerance_px
            inverse = _put(inverse, moving, v)
            kept = unsettled.nonzero()[:, 0]
            moving = kept if moving is None else moving[kept]
            base, v = base[kept], v[kept]
        inverse = _put(inverse, moving, v)
    return inverse.reshape(guess.shape)


def _put(inverse: Any, moving: Any, v: Any) -> Any:
    """*inverse* with the pixels *moving* (None: all of them) at *v*."""
    if moving is None:
        return v
    inverse[moving] = v
    return inverse


def _read(u: Any, points: Any) -> Any:
    """The ``(1, 2, H, W)`` field *u* read bilinearly at *points* ``(n, 2)``, as ``(n, 2)``.

    On the CPU the points go as one batch per torch thread: ``grid_sample`` runs one image's
    points on one thread there.
    """
    import torch
    import torch.nn.functional as F

    count = len(points)
    batches = max(1, min(torch.get_num_threads(), count)) if u.device.type == "cpu" else 1
    per = -(-count // batches)
    grid = F.pad(points, (0, 0, 0, per * batches - count)).reshape(batches, 1, per, 2)
    read = F.grid_sample(
        u.expand(batches, -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return read.permute(0, 2, 3, 1).reshape(-1, 2)[:count]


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
