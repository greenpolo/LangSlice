"""Smoothing a folding map only around its folds."""

from __future__ import annotations

import numpy as np

UNFOLD_SIGMAS_PX = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
"""The Gaussian widths, in pixels of the map's grid, tried in turn."""
UNFOLD_MIN_JACOBIAN = 0.05
"""The least Jacobian determinant, against the map's median, an unfolded map keeps; a pixel below
it counts as folded."""


def jacobian_ratio(points: np.ndarray) -> np.ndarray:
    """Each pixel's Jacobian determinant of *points* ``(H, W, 2)``, against the median's size."""
    dx_dy, dx_dx = np.gradient(np.asarray(points, dtype=np.float64)[..., 0])
    dy_dy, dy_dx = np.gradient(np.asarray(points, dtype=np.float64)[..., 1])
    determinant = dx_dx * dy_dy - dx_dy * dy_dx
    return determinant / (float(np.median(np.abs(determinant))) or 1.0)


def folds(points: np.ndarray) -> bool:
    """Whether any pixel of *points* is folded (:data:`UNFOLD_MIN_JACOBIAN`)."""
    return bool((jacobian_ratio(points) < UNFOLD_MIN_JACOBIAN).any())


def unfold(points: np.ndarray, linear: np.ndarray) -> tuple[np.ndarray, float]:
    """*points* ``(H, W, 2)`` (each pixel's point, any units) with their residual over *linear*
    (the same pixels under an affine) smoothed only around their folds: at each of
    :data:`UNFOLD_SIGMAS_PX` in turn the residual near the folded pixels blends toward its
    smoothed self, the rest kept as it is, until nothing folds; the last width tried. (Made by an
    agent in its own library copy, dogfood round 2026-12-17: a whole-map blur also flattened warps
    far from any fold.)"""
    import cv2

    base = np.asarray(linear, dtype=np.float32)
    residual = np.asarray(points, dtype=np.float32) - base
    moved = base + residual
    sigma = 0.0
    for sigma in UNFOLD_SIGMAS_PX:
        folded = (jacobian_ratio(moved) < UNFOLD_MIN_JACOBIAN).astype(np.float32)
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
