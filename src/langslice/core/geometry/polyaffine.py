"""A log-Euclidean polyaffine transform: pieces of an image each moved by its own affine, the
ground between carried by the flow that blends the affines' logarithms (Arsigny, Commowick,
Pennec and Ayache, "A Fast and Log-Euclidean Polyaffine Framework for Locally Linear
Registration", J Math Imaging Vis 2009).

Piece ``i`` moves along ``exp(t L_i)``, ``L_i = log(A_i)`` of its 3x3 homogeneous affine, for
``t`` from 0 to 1. A point at ``x`` at time ``t`` moves with the velocity
``sum_i w_i L_i x / sum_i w_i``, where ``w_i = 1 / d_i**2`` and ``d_i`` is the distance, in grid
pixels, from the piece's starting pixels to ``exp(-t L_i) x``, the point carried back along the
piece's own path. The weights travel with the pieces: a point of piece ``i`` keeps ``d_i = 0`` and
so moves by ``A_i`` alone, however far the piece turns (fixed weights would let a point that
turns out of its piece's footprint take its neighbours' velocity). The map is the flow of a smooth
velocity field, so it is invertible and never folds; its inverse is the same flow run backwards
from ``t = 1``, exact up to the integration's error. The weights are those of inverse distance to
the power 2, whose normalized form has no slope where a piece ends.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from langslice.core.geometry.bands import joined


@dataclass(frozen=True)
class FlowSteps:
    """How the flow is integrated: *steps* fourth-order Runge-Kutta steps over ``t`` in [0, 1]
    (measured 0.015 px at most from the affine inside a 500 px piece turned 93 degrees); a pixel of
    a piece counts as *inside_px* from it, so the other pieces' weight there is at most
    ``(inside_px / gap)**2`` of its own."""

    steps: int = 8
    inside_px: float = 1e-3


FLOW_STEPS = FlowSteps()


def affine_log(affine: np.ndarray) -> np.ndarray:
    """The real logarithm of a 3x3 homogeneous affine. ``ValueError`` for one that mirrors or
    flattens (its linear part's determinant is 0 or less) or turns by half a turn, which have
    none."""
    from scipy.linalg import logm

    held = np.asarray(affine, dtype=np.float64)
    if float(np.linalg.det(held[:2, :2])) <= 0:
        raise ValueError("it mirrors or flattens the piece (its determinant is 0 or less)")
    found = np.asarray(logm(held), dtype=np.complex128)
    real, imaginary = np.real(found), np.imag(found)
    if np.abs(imaginary).max() > 1e-9 * max(1.0, float(np.abs(real).max())):
        raise ValueError("it turns the piece by half a turn")
    return np.ascontiguousarray(real, dtype=np.float64)


@dataclass(frozen=True)
class Polyaffine:
    """Pieces of a ``(height, width)`` grid, each with the affine that moves it
    (:meth:`of`)."""

    shape: tuple[int, int]
    distances: tuple[np.ndarray, ...]
    logs: tuple[np.ndarray, ...]

    @classmethod
    def of(cls, insides: Sequence[np.ndarray], affines: Sequence[np.ndarray]) -> Polyaffine:
        """The pieces *insides* (bool, one grid) moved by *affines* (3x3, grid pixels to grid
        pixels). ``ValueError`` for an empty piece or an affine with no real logarithm
        (:func:`affine_log`)."""
        from scipy import ndimage

        if len(insides) != len(affines) or not insides:
            raise ValueError("give one affine per piece, at least one piece")
        logs: list[np.ndarray] = []
        for at, affine in enumerate(affines):
            try:
                logs.append(affine_log(affine))
            except ValueError as exc:
                raise ValueError(f"piece {at}'s map has no logarithm: {exc}") from exc
        distances: list[np.ndarray] = []
        for at, inside in enumerate(insides):
            held = np.asarray(inside, dtype=bool)
            if not held.any():
                raise ValueError(f"piece {at} has no pixels")
            distances.append(np.asarray(ndimage.distance_transform_edt(~held), dtype=np.float32))
        height, width = distances[0].shape
        return cls((int(height), int(width)), tuple(distances), tuple(logs))

    def weights(self, points: np.ndarray, t: float = 0.0) -> list[np.ndarray]:
        """Each piece's share (summing to 1) at *points* ``(..., 2)`` at time *t*."""
        x, y = points[..., 0], points[..., 1]
        raw = [self._weight(at, x, y, t) for at in range(len(self.logs))]
        total = np.sum(raw, axis=0)
        return [held / total for held in raw]

    def carry(self, points: np.ndarray, *, inverse: bool = False) -> np.ndarray:
        """*points* ``(height, width, 2)`` ``(x, y)`` grid pixels moved by the transform, or by
        its inverse; float64."""
        held = np.asarray(points, dtype=np.float64)
        if len(self.logs) == 1:
            from scipy.linalg import expm

            matrix = expm(-self.logs[0] if inverse else self.logs[0])
            return held @ matrix[:2, :2].T + matrix[:2, 2]
        return joined(lambda rows: self._integrated(held[rows], inverse), held.shape[:2])

    def _integrated(self, points: np.ndarray, inverse: bool) -> np.ndarray:
        steps = FLOW_STEPS.steps
        h = (-1.0 if inverse else 1.0) / steps
        x, y = points[..., 0].copy(), points[..., 1].copy()
        t = 1.0 if inverse else 0.0
        for _ in range(steps):
            ax, ay = self._velocity(x, y, t)
            bx, by = self._velocity(x + h / 2 * ax, y + h / 2 * ay, t + h / 2)
            cx, cy = self._velocity(x + h / 2 * bx, y + h / 2 * by, t + h / 2)
            dx, dy = self._velocity(x + h * cx, y + h * cy, t + h)
            x = x + h / 6 * (ax + 2 * bx + 2 * cx + dx)
            y = y + h / 6 * (ay + 2 * by + 2 * cy + dy)
            t += h
        return np.stack([x, y], axis=-1)

    def _velocity(self, x: np.ndarray, y: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        vx, vy, total = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
        for at, log in enumerate(self.logs):
            weight = self._weight(at, x, y, t)
            vx += weight * (log[0, 0] * x + log[0, 1] * y + log[0, 2])
            vy += weight * (log[1, 0] * x + log[1, 1] * y + log[1, 2])
            total += weight
        return vx / total, vy / total

    def _weight(self, at: int, x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        """``1 / d**2`` of piece *at* at time *t*: *d* its distance at the point carried back
        along its path, read bilinearly, plus how far that point lies past the grid's edge."""
        import cv2
        from scipy.linalg import expm

        back = expm(-t * self.logs[at])
        bx = back[0, 0] * x + back[0, 1] * y + back[0, 2]
        by = back[1, 0] * x + back[1, 1] * y + back[1, 2]
        height, width = self.shape
        cx, cy = np.clip(bx, 0, width - 1), np.clip(by, 0, height - 1)
        read = cv2.remap(
            self.distances[at], cx.astype(np.float32), cy.astype(np.float32), cv2.INTER_LINEAR
        )
        distance = np.maximum(read + np.hypot(bx - cx, by - cy), FLOW_STEPS.inside_px)
        return 1.0 / (distance * distance)
