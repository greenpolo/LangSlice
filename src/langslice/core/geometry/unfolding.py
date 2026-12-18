"""Smoothing a folding map only around its folds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Unfolding:
    """*sigmas_px* are the Gaussian widths, in pixels of the map's grid, tried in turn;
    *min_jacobian* is the least Jacobian determinant, against the map's median, an unfolded map
    keeps (a pixel below it counts as folded)."""

    sigmas_px: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
    min_jacobian: float = 0.05


UNFOLDING = Unfolding()


def jacobian_ratio(points: np.ndarray) -> np.ndarray:
    """Each pixel's Jacobian determinant of *points* ``(H, W, 2)``, against the median's size."""
    held = np.asarray(points, dtype=np.float64)
    dx_dy, dx_dx = np.gradient(held[..., 0])
    dy_dy, dy_dx = np.gradient(held[..., 1])
    determinant = dx_dx * dy_dy - dx_dy * dy_dx
    return determinant / (float(np.median(np.abs(determinant))) or 1.0)


def folds(points: np.ndarray) -> bool:
    """Whether any pixel of *points* is folded (:class:`Unfolding`)."""
    return bool((jacobian_ratio(points) < UNFOLDING.min_jacobian).any())


def unfold(points: np.ndarray, linear: np.ndarray) -> tuple[np.ndarray, float]:
    """*points* ``(H, W, 2)`` (each pixel's point, any units) with their residual over *linear*
    (the same pixels under an affine) smoothed only around their folds: at each of
    :class:`Unfolding`'s widths in turn the residual near the folded pixels blends toward its
    smoothed self, the rest kept as it is, until nothing folds; the last width tried. Only the
    folds' surroundings are smoothed because a whole-map blur also flattens warps far from any
    fold."""
    import cv2

    base = np.asarray(linear, dtype=np.float32)
    residual = np.asarray(points, dtype=np.float32) - base
    moved = base + residual
    sigma = 0.0
    for sigma in UNFOLDING.sigmas_px:
        folded = (jacobian_ratio(moved) < UNFOLDING.min_jacobian).astype(np.float32)
        if not folded.any():
            break
        reach = int(np.ceil(3 * sigma))
        near = cv2.dilate(folded, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
        weight = cv2.GaussianBlur(near, (0, 0), sigma)[..., None]
        smooth = np.stack(
            [cv2.GaussianBlur(residual[..., k], (0, 0), sigma) for k in range(2)], axis=-1
        )
        residual = residual + (smooth - residual) * weight
        moved = base + residual
    return moved.astype(np.float64), float(sigma)
