"""Landmark pairs whose thin-plate spline follows a dense map closely."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree

from langslice.core.geometry.thin_plate import ThinPlateKernel

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

BATCH = 64
LOCAL_SIDE = 13
LOCAL_SPAN = 2.0
MAX_REFINE = 4
BLOCK_GAPS = 2.0
NEAR_GAPS = 4.0
WATCH_FRACTION = 0.25
MIN_JACOBIAN = 1e-6
NEWTON_STEPS = 12
NEWTON_STOP_MM = 1e-9


class ExactMap(Protocol):
    """A dense map known exactly at any image point."""

    def pairs(self, points_px: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The source and target millimetres of N-by-2 image pixel ``[x, y]``
        points: where they sit before the map and where it takes them.
        """
        ...


@dataclass(frozen=True)
class Samples:
    """Image points with their exact pairs and region membership.

    Parameters
    ----------
    in_region
        Whether the point lies in the region that matters.
    stretch
        N-by-2-by-2: the exact map's derivative there (target by source), which
        carries a section-side error to the atlas side.
    """

    points_px: FloatArray
    source_mm: FloatArray
    target_mm: FloatArray
    in_region: BoolArray
    stretch: FloatArray


@dataclass(frozen=True)
class Spacing:
    """The distances the greedy placement keeps: min gap, batch gap and search step, in pixels."""

    min_gap_px: float
    batch_gap_px: float
    step_px: float


@dataclass(frozen=True)
class Pairs:
    """Landmark pairs: image points, their ``source_mm`` before the map and ``target_mm`` after."""

    points_px: FloatArray
    source_mm: FloatArray
    target_mm: FloatArray

    def joined(self, other: Pairs) -> Pairs:
        """These pairs followed by *other*."""
        return Pairs(
            points_px=np.vstack((self.points_px, other.points_px)),
            source_mm=np.vstack((self.source_mm, other.source_mm)),
            target_mm=np.vstack((self.target_mm, other.target_mm)),
        )

    def subset(self, kept: BoolArray) -> Pairs:
        """The pairs *kept* marks (one flag per pair), in order."""
        return Pairs(
            points_px=self.points_px[kept],
            source_mm=self.source_mm[kept],
            target_mm=self.target_mm[kept],
        )


def pairs_at(exact: ExactMap, points_px: FloatArray) -> Pairs:
    """Pair image points with where the exact map puts them."""
    source, target = exact.pairs(points_px)
    return Pairs(points_px=points_px, source_mm=source, target_mm=target)


@dataclass(frozen=True)
class Placed:
    """The pairs a placement chose, the ``rounds`` run and the pairs ``dropped`` for folding."""

    pairs: Pairs
    rounds: int
    dropped: int


@dataclass(frozen=True)
class ErrorStats:
    """An error's distribution in millimetres: median, 95th and 99th percentiles, maximum."""

    median_mm: float
    p95_mm: float
    p99_mm: float
    max_mm: float


@dataclass(frozen=True)
class Accuracy:
    """A spline's measured difference from the exact map.

    Parameters
    ----------
    atlas
        Atlas side: where the spline draws a section point against where the
        exact map draws it.
    section
        Section side: where the spline samples the section for a target against
        where the exact map samples it.
    probes
        Held-out probe points measured (inside the region).
    unconverged
        Probes where Newton's method did not converge; their atlas-side error
        is taken as at least the section-side one.
    min_jacobian
        The smallest Jacobian determinant of the pull-back at the probes.
    """

    atlas: ErrorStats
    section: ErrorStats
    probes: int
    unconverged: int
    min_jacobian: float


def pullback(source_mm: FloatArray, target_mm: FloatArray) -> ThinPlateKernel:
    """The interpolating thin-plate spline from targets to sources (the pull-back
    a resampler uses) for the pairs ``source_mm`` and ``target_mm``.
    """
    return ThinPlateKernel(target_mm, source_mm, max_points=len(source_mm))


def folded_at(kernel: ThinPlateKernel, target_mm: FloatArray) -> BoolArray:
    """True where the pull-back's Jacobian determinant at the atlas-side
    *target_mm* is at or below :data:`MIN_JACOBIAN`, or not finite.
    """
    determinant = determinants(kernel.jacobian(target_mm))
    return ~np.isfinite(determinant) | (determinant <= MIN_JACOBIAN)


def determinants(matrices: FloatArray) -> FloatArray:
    """The determinant of each of N 2-by-2 *matrices*."""
    product = matrices[:, 0, 0] * matrices[:, 1, 1]
    return product - matrices[:, 0, 1] * matrices[:, 1, 0]


def _lengths(vectors: FloatArray) -> FloatArray:
    return np.hypot(vectors[:, 0], vectors[:, 1])


def refine(
    start: Pairs,
    exact: ExactMap,
    search: Samples,
    spacing: Spacing,
    *,
    budget: int,
    tolerance_mm: float,
) -> Placed | None:
    """Grow a start set of pairs greedily where the spline errs most.

    *search* is the dense search grid: its region points are where errors are
    sought, all its points where folds are tested. *spacing* is the distances
    kept between pairs, *budget* the most pairs placed, *tolerance_mm* the
    largest atlas-side search error at which growing stops. Returns the pairs
    and how the placement went; None when the start's spline cannot be built or
    already folds.
    """
    try:
        kernel = pullback(start.source_mm, start.target_mm)
    except ValueError:
        return None
    checked = _refined(exact, search, spacing.step_px)
    jacobian = _jacobians(kernel, checked.target_mm)
    if np.any(_folds(jacobian)):
        return None
    watched = _watched(jacobian)
    history = [(start, kernel)]

    current = start
    candidates = search.points_px[search.in_region]
    blocked = np.zeros(len(candidates), dtype=bool)
    rounds = dropped = 0
    error = _atlas_error(kernel, search)
    while len(current.points_px) < budget and np.max(error) > tolerance_mm:
        count = min(BATCH, budget - len(current.points_px))
        order = np.argsort(-error, kind="stable")
        batch = _batch(candidates, order, blocked, current.points_px, spacing, count)
        if len(batch) == 0:
            break
        rounds += 1

        added = pairs_at(exact, candidates[batch])
        stretch = search.stretch[search.in_region][batch]
        nearby = _near(checked.points_px, added.points_px, NEAR_GAPS * spacing.min_gap_px)
        tested = checked.subset(nearby | watched)
        grown = _grow(current, added, stretch, exact, tested, spacing)
        block_px = BLOCK_GAPS * spacing.min_gap_px
        blocked |= _near(candidates, grown.dropped_px, block_px)
        dropped += len(grown.dropped_px)
        if grown.kernel is not None:
            current, kernel = grown.pairs, grown.kernel
            history.append((current, kernel))
            error = _atlas_error(kernel, search)
    final = _whole(history, checked)
    if final is not history[-1]:
        current, kernel = final
        error = _atlas_error(kernel, search)
    return Placed(
        pairs=current,
        rounds=rounds,
        dropped=dropped,
    )


@dataclass(frozen=True)
class _Grown:
    """Hold one round's pairs once its folding pairs are dropped."""

    pairs: Pairs
    kernel: ThinPlateKernel | None
    dropped_px: FloatArray


def _grow(
    current: Pairs,
    added: Pairs,
    stretch: FloatArray,
    exact: ExactMap,
    checked: Pairs,
    spacing: Spacing,
) -> _Grown:
    """Add pairs to a non-folding set, dropping those that make it fold."""
    around = _around(added.points_px, stretch, spacing.min_gap_px)
    local = pairs_at(exact, around)
    tested_px = np.vstack((checked.points_px, local.points_px))
    tested_mm = np.vstack((checked.target_mm, local.target_mm))
    kept = np.ones(len(added.points_px), dtype=bool)
    while kept.any():
        trial = current.joined(added.subset(kept))
        try:
            kernel = pullback(trial.source_mm, trial.target_mm)
        except ValueError:
            kernel = None
            folds = tested_px
        else:
            folds = tested_px[folded_at(kernel, tested_mm)]

        if kernel is not None and len(folds) == 0:
            dropped = added.points_px[~kept]
            return _Grown(pairs=trial, kernel=kernel, dropped_px=dropped)
        radius_px = BLOCK_GAPS * spacing.min_gap_px
        kept &= ~_culprits(added.points_px, kept, folds, radius_px)
    return _Grown(pairs=current, kernel=None, dropped_px=added.points_px)


def _around(points_px: FloatArray, stretch: FloatArray, gap_px: float) -> FloatArray:
    """Lay a fine square lattice around each point."""
    factors = _refinement(stretch)
    lattices = [np.empty((0, 2))]
    for factor in cast("list[int]", np.unique(factors).tolist()):
        side = (LOCAL_SIDE - 1) * factor + 1
        span = LOCAL_SPAN * gap_px
        offsets = np.linspace(-span, span, side)
        square = _square(offsets)
        centres = points_px[factors == factor]
        lattices.append((centres[:, None, :] + square[None]).reshape(-1, 2))
    return np.vstack(lattices)


def _jacobians(kernel: ThinPlateKernel, target_mm: FloatArray) -> FloatArray:
    """Take the pull-back's Jacobian determinant at atlas-side points."""
    return determinants(kernel.jacobian(target_mm))


def _folds(jacobian: FloatArray) -> BoolArray:
    """Mark the determinants of a fold or collapse."""
    return ~np.isfinite(jacobian) | (jacobian <= MIN_JACOBIAN)


def _watched(jacobian: FloatArray) -> BoolArray:
    """Mark the points whose Jacobian is low enough to watch for folds."""
    median = float(np.median(jacobian))
    return jacobian < WATCH_FRACTION * median


def _whole(
    history: list[tuple[Pairs, ThinPlateKernel]], checked: Pairs
) -> tuple[Pairs, ThinPlateKernel]:
    """Return the newest round whose spline folds nowhere on the grid."""
    for entry in reversed(history[1:]):
        if not np.any(_folds(_jacobians(entry[1], checked.target_mm))):
            return entry
    return history[0]


def _refined(exact: ExactMap, search: Samples, step_px: float) -> Pairs:
    """Spread fold-check points over each search point's cell."""
    factors = _refinement(search.stretch)
    lattices = [search.points_px[factors == 1]]
    for factor in cast("list[int]", np.unique(factors[factors > 1]).tolist()):
        offsets = ((np.arange(factor) + 0.5) / factor - 0.5) * step_px
        centres = search.points_px[factors == factor]
        square = _square(offsets)
        lattices.append((centres[:, None, :] + square[None]).reshape(-1, 2))
    return pairs_at(exact, np.vstack(lattices))


def _refinement(stretch: FloatArray) -> NDArray[np.int64]:
    """Count the refinement per side a stretch asks for (1 to MAX_REFINE)."""
    flat = stretch.reshape(-1, 4)
    squares = flat * flat
    frobenius = squares[:, 0] + squares[:, 1] + squares[:, 2] + squares[:, 3]
    determinant = determinants(stretch)
    spread = np.sqrt(np.maximum(frobenius**2 - 4.0 * determinant**2, 0.0))
    largest = np.sqrt(0.5 * (frobenius + spread))
    factors = np.ceil(np.nan_to_num(largest, nan=MAX_REFINE))
    return np.clip(factors, 1, MAX_REFINE).astype(np.int64)


def _square(offsets: FloatArray) -> FloatArray:
    """Lay the square lattice of all pairs of *offsets*."""
    grid_x, grid_y = np.meshgrid(offsets, offsets)
    return np.column_stack((grid_x.ravel(), grid_y.ravel()))


def _culprits(
    added_px: FloatArray,
    kept: BoolArray,
    folds_px: FloatArray,
    radius_px: float,
) -> BoolArray:
    """Mark the kept new pairs near a fold, or all when none is near."""
    near = kept & _near(added_px, folds_px, radius_px)
    if near.any():
        return near
    return kept


def _near(
    candidates_px: FloatArray,
    centres_px: FloatArray,
    radius_px: float,
) -> BoolArray:
    """Mark the candidates within a radius of any centre."""
    if len(centres_px) == 0:
        return np.zeros(len(candidates_px), dtype=bool)
    return _nearest(candidates_px, centres_px) <= radius_px


def _nearest(points_px: FloatArray, centres_px: FloatArray) -> FloatArray:
    """Measure each point's distance to its nearest centre."""
    distances, _index = KDTree(centres_px).query(points_px)
    return np.asarray(distances, dtype=np.float64)


def _batch(
    candidates_px: FloatArray,
    order: NDArray[np.intp],
    blocked: BoolArray,
    points_px: FloatArray,
    spacing: Spacing,
    count: int,
) -> NDArray[np.intp]:
    """Choose up to *count* candidates in *order*, kept apart."""
    gap = _nearest(candidates_px, points_px)
    eligible = order[~blocked[order] & (gap[order] > spacing.min_gap_px)]
    batch: list[int] = []
    for index in cast("list[int]", eligible.tolist()):
        if batch:
            chosen = candidates_px[batch]
            apart = _lengths(chosen - candidates_px[index : index + 1])
            if np.min(apart) <= spacing.batch_gap_px:
                continue
        batch.append(index)
        if len(batch) == count:
            break
    return np.asarray(batch, dtype=np.intp)


def _atlas_error(kernel: ThinPlateKernel, search: Samples) -> FloatArray:
    """Estimate the atlas-side error at the search grid's region points."""
    inside = search.in_region
    estimate = kernel.forward(search.target_mm[inside])
    section = estimate - search.source_mm[inside]
    stretch = search.stretch[inside]
    atlas = stretch[:, :, 0] * section[:, :1] + stretch[:, :, 1] * section[:, 1:]
    return _lengths(atlas)


def accuracy(kernel: ThinPlateKernel, probes: Samples) -> Accuracy:
    """Measure a pull-back spline against the exact map at held-out *probes*
    (points never used to choose the pairs; those in the region are measured).
    """
    inside = probes.in_region
    source, target = probes.source_mm[inside], probes.target_mm[inside]
    section = _lengths(kernel.forward(target) - source)

    landed, converged = _inverse(kernel, source, target)
    atlas = _lengths(landed - target)
    atlas[~converged] = np.maximum(atlas[~converged], section[~converged])

    determinant = determinants(kernel.jacobian(target))
    return Accuracy(
        atlas=_stats(atlas),
        section=_stats(section),
        probes=len(source),
        unconverged=int(np.sum(~converged)),
        min_jacobian=float(np.min(determinant)),
    )


def _inverse(
    kernel: ThinPlateKernel,
    source_mm: FloatArray,
    start_mm: FloatArray,
) -> tuple[FloatArray, BoolArray]:
    """Invert the pull-back at *source_mm* by Newton's method."""
    landed = start_mm.copy()
    step_mm = np.full(len(landed), np.inf)
    for _ in range(NEWTON_STEPS):
        residual = kernel.forward(landed) - source_mm
        jacobian = kernel.jacobian(landed)
        solved = np.linalg.solve(jacobian, residual[..., None])
        step = cast("FloatArray", solved[..., 0])
        landed -= step
        step_mm = _lengths(step)
        if np.max(step_mm) < NEWTON_STOP_MM:
            break
    residual_mm = _lengths(kernel.forward(landed) - source_mm)
    return landed, (residual_mm < 1e-6) & np.isfinite(step_mm)


def _stats(error_mm: FloatArray) -> ErrorStats:
    """Summarize an error by its median, percentiles and maximum."""
    if len(error_mm) == 0:
        return ErrorStats(median_mm=0.0, p95_mm=0.0, p99_mm=0.0, max_mm=0.0)
    return ErrorStats(
        median_mm=float(np.percentile(error_mm, 50)),
        p95_mm=float(np.percentile(error_mm, 95)),
        p99_mm=float(np.percentile(error_mm, 99)),
        max_mm=float(np.max(error_mm)),
    )
