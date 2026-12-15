"""The numbers an LDDMM fit takes from its images: the regularizer's weight and the step.

STalign 2.0 chooses both from the data (Clifton et al. 2023; its
``_prefit.py``), and :class:`~langslice.engines._lddmm.engine.LDDMMRegistration`
takes them the same way when it is not given them:

- :func:`regularizer_sd` turns the expected displacement into the
  regularizer's standard deviation (STalign's ``sigmaR``), so the prior allows
  displacements of about that many micrometres whatever the pixel size, the
  intensity scale of the fixed image, the kernel and the steps;
- :func:`stable_step` is the gradient step on the velocity: the step of
  earlier STalign versions scaled to the curvature of the matching term, then
  lowered to what keeps gradient descent stable (the largest eigenvalue of
  the kernel-smoothed Gauss-Newton curvature, by subspace iteration).

Every array is in (row, column) order here; the points are the fixed
image's pixels read in the moving image's frame, micrometres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Steps:
    """STalign's constants for these choices.

    ``prior_constant`` is ``C_2`` of the prior variance ``sigmaR^2 / (C_2 pi a^2)``
    of the regularizer at power 2; ``pixel_size_um`` the pixel at which the
    regularizer's weight was first tuned; ``velocity_step`` the velocity step
    of earlier versions, kept at the curvature ``curvature_reference`` times
    the matching variance; ``step_limit`` the largest step times curvature
    allowed; ``eigen_block`` vectors, ``eigen_iterations`` and ``eigen_tolerance``
    the subspace iteration's; ``histogram_bins`` find the background level.
    """

    prior_constant: float = 12.0
    pixel_size_um: float = 30.0
    velocity_step: float = 2e3
    curvature_reference: float = 1.1
    step_limit: float = 1.0
    eigen_block: int = 8
    eigen_iterations: int = 100
    eigen_tolerance: float = 1e-6
    histogram_bins: int = 256


STEPS = _Steps()


def _background_level(values: np.ndarray) -> float:
    """The most common intensity of one channel (a histogram's mode)."""
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return low
    counts, edges = np.histogram(values, bins=STEPS.histogram_bins, range=(low, high))
    peak = int(np.argmax(counts))
    return 0.5 * (edges[peak] + edges[peak + 1]) if peak > 0 else low


def intensity_scale(fixed: np.ndarray) -> float:
    """The typical tissue intensity of *fixed* ``(C, H, W)``: the rms over
    channels of ``sum (J - b)^2 / sum |J - b|``, ``b`` the background level;
    1 for a constant image."""
    squares = []
    for channel in np.asarray(fixed, np.float64).reshape(fixed.shape[0], -1):
        offset = channel - _background_level(channel)
        total = np.abs(offset).sum()
        squares.append((np.sum(offset * offset) / total) ** 2 if total > 0 else 0.0)
    scale = float(np.sqrt(np.mean(squares)))
    return scale if scale > 0 else 1.0


def regularizer_sd(
    displacement_um: float,
    *,
    kernel_um: float,
    time_steps: int,
    pixel_um: float,
    matching_sd: float,
    tissue_intensity: float,
) -> float:
    """``sigmaR`` for an expected displacement of *displacement_um*:
    ``d sqrt(12 pi) a sqrt(nt) (dx / 30) sigmaM / s_J`` with *pixel_um* the
    fixed image's pixel in the moving image's micrometres (``dx``)."""
    return (
        float(displacement_um)
        * math.sqrt(STEPS.prior_constant * math.pi)
        * kernel_um
        * math.sqrt(time_steps)
        * (pixel_um / STEPS.pixel_size_um)
        * matching_sd
        / tissue_intensity
    )


@dataclass(frozen=True)
class SourceGrid:
    """The image a fit samples: ``values`` ``(K, h, w)`` whose pixel
    ``(i, j)`` sits at ``origin_um + (i, j) * spacing_um`` (row, column)."""

    values: np.ndarray
    origin_um: tuple[float, float]
    spacing_um: tuple[float, float]


def _sampled(source: SourceGrid, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The source and its gradient at *points* ``(n, 2)``: ``(K, n)`` and
    ``(K, n, 2)``, bilinear with the border carried on (the gradient 0 along
    an axis a point lies past)."""
    picked = []
    for axis in range(2):
        count = source.values.shape[1 + axis]
        step = source.spacing_um[axis]
        index = (points[:, axis] - source.origin_um[axis]) / step
        outside = (index < 0) | (index > count - 1)
        index = np.clip(index, 0, count - 1)
        low = np.clip(np.floor(index).astype(np.int64), 0, max(count - 2, 0))
        picked.append((low, np.minimum(low + 1, count - 1), index - low, outside, step))
    (r0, r1, fr, out_r, step_r), (c0, c1, fc, out_c, step_c) = picked
    values = np.empty((source.values.shape[0], len(points)))
    gradient = np.empty((source.values.shape[0], len(points), 2))
    for k, image in enumerate(source.values):
        a, b, c, d = image[r0, c0], image[r0, c1], image[r1, c0], image[r1, c1]
        values[k] = (1 - fr) * ((1 - fc) * a + fc * b) + fr * ((1 - fc) * c + fc * d)
        gradient[k, :, 0] = np.where(out_r, 0.0, ((1 - fc) * (c - a) + fc * (d - b)) / step_r)
        gradient[k, :, 1] = np.where(out_c, 0.0, ((1 - fr) * (b - a) + fr * (d - c)) / step_c)
    return values, gradient


def _gradient_energy(image: np.ndarray, spacing_um: tuple[float, float]) -> float:
    """The sum over pixels of ``|grad image|^2`` per micrometre."""
    rows, cols = np.gradient(image, *spacing_um)
    return float(np.sum(rows * rows + cols * cols))


def _matching_curvature(
    fixed: np.ndarray, source: SourceGrid, points: np.ndarray, pixel_um: tuple[float, float]
) -> float:
    """STalign's curvature scale of the matching term: the fixed image's
    variance times the mean over source channels of the moved source's
    gradient energy over its variance."""
    height, width = fixed.shape[1:]
    values, _gradient = _sampled(source, points)
    variance = float(sum(np.var(c) for c in fixed.reshape(fixed.shape[0], -1) if np.ptp(c) > 0))
    terms = [
        _gradient_energy(moved.reshape(height, width), pixel_um) / np.var(moved)
        for moved, own in zip(values, source.values, strict=True)
        if np.var(moved) > 0 and np.ptp(own) > 0
    ]
    if terms:
        return variance * float(np.mean(terms))
    return sum(_gradient_energy(channel, pixel_um) for channel in fixed)


_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
_PAIRS = [(a, b) for a in range(4) for b in range(a, 4)]


def _cells(nodes: list[np.ndarray], points: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Each point's velocity-grid cell and fractions, and whether it lies on the grid."""
    held: list[np.ndarray] = []
    inside = np.ones(len(points), bool)
    for axis, axis_nodes in enumerate(nodes):
        count, step = len(axis_nodes), float(axis_nodes[1] - axis_nodes[0])
        index = (points[:, axis] - float(axis_nodes[0])) / step
        inside &= (index >= 0) & (index <= count - 1)
        low = np.clip(np.floor(index).astype(np.int64), 0, count - 2)
        held += [low, np.clip(index - low, 0.0, 1.0)]
    return held, inside


class _Curvature:
    """The Gauss-Newton curvature of the matching term in the velocity grid's
    node displacements at the identity, with every matching weight 1 and the
    contrast of a perfectly correlated source (STalign's ``_Curvature``)."""

    def __init__(
        self,
        fixed: np.ndarray,
        source: SourceGrid,
        points: np.ndarray,
        nodes: list[np.ndarray],
        matching_sd: float,
    ) -> None:
        values, gradient = _sampled(source, points)
        variance = float(sum(np.var(c) for c in fixed.reshape(fixed.shape[0], -1) if np.ptp(c) > 0))
        spread = values.var(axis=1)
        used = [k for k in range(values.shape[0]) if spread[k] > 0 and np.ptp(source.values[k]) > 0]
        weight = variance / matching_sd**2 / len(used) if used and variance > 0 else 0.0
        self.nodes = nodes
        self.moments: np.ndarray | None = None
        self.box = (0, 0, 0, 0)
        (r0, _fr, c0, _fc), inside = _cells(nodes, points)
        if not inside.any() or weight == 0.0:
            return
        low = (int(r0[inside].min()), int(c0[inside].min()))
        high = (int(r0[inside].max()), int(c0[inside].max()))
        self.box = (low[0], low[1], high[0] - low[0] + 1, high[1] - low[1] + 1)
        self.moments = np.zeros((len(_PAIRS), 3, self.box[2] * self.box[3]))
        tensor = np.zeros((len(points), 3))
        for k in used:
            g = gradient[k]
            tensor += (
                np.stack((g[:, 0] * g[:, 0], g[:, 0] * g[:, 1], g[:, 1] * g[:, 1]), 1) / spread[k]
            )
        self._add(points, tensor * weight)

    def _add(self, points: np.ndarray, tensor: np.ndarray) -> None:
        assert self.moments is not None
        (r0, fr, c0, fc), inside = _cells(self.nodes, points)
        b0, b1, _n0, n1 = self.box
        cell = (r0[inside] - b0) * n1 + (c0[inside] - b1)
        fr, fc, held = fr[inside], fc[inside], tensor[inside]
        corner = ((1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc)
        for p, (a, b) in enumerate(_PAIRS):
            both = corner[a] * corner[b]
            for c in range(3):
                self.moments[p, c] += np.bincount(
                    cell, weights=both * held[:, c], minlength=self.moments.shape[2]
                )

    def apply(self, field: np.ndarray) -> np.ndarray:
        """``H u`` for each field of a block ``(n0, n1, 2, B)`` on the velocity grid."""
        assert self.moments is not None
        out = np.zeros_like(field)
        b0, b1, n0, n1 = self.box
        moments = self.moments.reshape((len(_PAIRS), 3, n0, n1) + (1,) * (field.ndim - 3))
        at = [field[b0 + da : b0 + da + n0, b1 + db : b1 + db + n1] for da, db in _CORNERS]
        summed = [np.zeros((n0, n1) + field.shape[2:]) for _ in _CORNERS]
        for p, (a, b) in enumerate(_PAIRS):
            for x, y in ((a, b), (b, a)) if a != b else ((a, b),):
                summed[x][:, :, 0] += (
                    moments[p, 0] * at[y][:, :, 0] + moments[p, 1] * at[y][:, :, 1]
                )
                summed[x][:, :, 1] += (
                    moments[p, 1] * at[y][:, :, 0] + moments[p, 2] * at[y][:, :, 1]
                )
        for (da, db), held in zip(_CORNERS, summed, strict=True):
            out[b0 + da : b0 + da + n0, b1 + db : b1 + db + n1] += held
        return out


def smoothing_kernel(nodes: list[np.ndarray], kernel_um: float, power: float) -> np.ndarray:
    """``(1 + 2 a^2 sum((1 - cos(2 pi k / n)) / spacing^2))^(-2 power)`` on the
    full FFT grid of *nodes*: the kernel that smooths the velocity's gradient."""
    symbol = np.ones(())
    for axis, axis_nodes in enumerate(nodes):
        count, step = len(axis_nodes), float(axis_nodes[1] - axis_nodes[0])
        shape = [1] * len(nodes)
        shape[axis] = count
        wave = np.arange(count, dtype=np.float64) / count
        symbol = symbol + 2.0 * kernel_um**2 * (
            (1.0 - np.cos(2.0 * np.pi * wave)) / step**2
        ).reshape(shape)
    return symbol ** (-2.0 * power)


def _largest_eigenvalue(curvature: _Curvature, kernel: np.ndarray, time_steps: int) -> float:
    """The largest eigenvalue of ``K^1/2 H K^1/2`` over the velocity, by
    subspace iteration with Rayleigh-Ritz from a fixed start, over the time steps."""
    if curvature.moments is None or not np.any(curvature.moments):
        return 0.0
    count = 2 * kernel.size
    block = min(STEPS.eigen_block, count)
    shape = kernel.shape + (2, block)
    root = np.sqrt(kernel)[..., None, None]

    def applied(vectors: np.ndarray) -> np.ndarray:
        smooth = np.fft.ifft2(np.fft.fft2(vectors.reshape(shape), axes=(0, 1)) * root, axes=(0, 1))
        bent = np.fft.fft2(curvature.apply(smooth.real), axes=(0, 1)) * root
        return np.fft.ifft2(bent, axes=(0, 1)).real.reshape(count, block)

    vectors, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((count, block)))
    largest = 0.0
    for _ in range(STEPS.eigen_iterations):
        moved = applied(vectors)
        found = float(np.linalg.eigvalsh(0.5 * (vectors.T @ moved + moved.T @ vectors))[-1])
        done = abs(found - largest) <= STEPS.eigen_tolerance * abs(found)
        largest = found
        if done or not largest > 0:
            break
        vectors, _ = np.linalg.qr(moved)
    return max(largest, 0.0) / time_steps


def stable_step(
    fixed: np.ndarray,
    source: SourceGrid,
    points: np.ndarray,
    *,
    pixel_um: tuple[float, float],
    nodes: list[np.ndarray],
    kernel: np.ndarray,
    matching_sd: float,
    regularizer_sd: float,
    time_steps: int,
) -> float:
    """The velocity's gradient step: :attr:`_Steps.velocity_step` times
    ``sigmaM^2 * 1.1 / G`` (``G`` the matching term's curvature scale), at
    most ``1 / (lambda + DV / sigmaR^2)``. *points* ``(H * W, 2)`` are the
    fixed pixels in the source's micrometres, *pixel_um* the fixed pixel
    there, *nodes* the velocity grid's and *kernel* its smoothing kernel
    (``(1 - a^2 Laplacian)^(-2p)`` on the full FFT grid)."""
    scale = _matching_curvature(fixed, source, points, pixel_um)
    factor = (
        matching_sd**2 * STEPS.curvature_reference / scale
        if np.isfinite(scale) and scale > 0
        else 1.0
    )
    step = STEPS.velocity_step * factor
    cell = float(np.prod([axis[1] - axis[0] for axis in nodes]))
    curvature = _Curvature(fixed, source, points, nodes, matching_sd)
    largest = _largest_eigenvalue(curvature, kernel, time_steps) + cell / regularizer_sd**2
    if largest > 0 and step * largest > STEPS.step_limit:
        step = STEPS.step_limit / largest
    return step
