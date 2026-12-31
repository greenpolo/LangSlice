"""A deformation as thin-plate spline landmark pairs in an ABBA or QuPath world frame: pairs
grown greedily where the spline errs most until it is within a tolerance of the deformation, or
(when every start folds) the largest even grid whose spline does not fold."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree

from langslice.core.geometry.affine import pixel_center_map
from langslice.core.geometry.thin_plate import ThinPlateKernel
from langslice.core.geometry.transforms import AffineTransform, Transform

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Growth:
    """How the pairs are placed, in steps of the search lattice (``search_side`` steps along
    the file's long edge): at most ``max_points``, starting from ``start_points`` (then
    ``small_start_points``) over the tissue widened by ``start_margin``, with a
    ``frame_side``-square frame outside it; pairs kept ``min_gap_steps`` apart, a round's
    ``batch`` of new pairs ``batch_gap_steps`` apart; folds checked on a ``local_side``-square
    lattice ``local_span`` gaps around each new pair, near ones within ``near_gaps``, the cells
    refined by the stretch up to ``max_refine``, and pairs within ``block_gaps`` of a fold
    dropped; points whose Jacobian is under ``watch_fraction`` of the median always checked;
    the tissue is the region when it holds ``min_region_fraction`` of the file."""

    max_points: int = 33 * 33
    start_points: int = 17 * 17
    small_start_points: int = 9 * 9
    start_margin: float = 0.05
    frame_side: int = 9
    search_side: int = 320
    min_gap_steps: float = 1.5
    batch_gap_steps: float = 8.0
    batch: int = 64
    local_side: int = 13
    local_span: float = 2.0
    max_refine: int = 4
    block_gaps: float = 2.0
    near_gaps: float = 4.0
    watch_fraction: float = 0.25
    min_region_fraction: float = 0.01
    grid_sides: tuple[int, ...] = (33, 25, 17, 9)
    tolerance_mm: float = 0.005


GROWTH = Growth()
MAX_POINTS = GROWTH.max_points
MIN_JACOBIAN = 1e-6
NEWTON_STEPS = 12
NEWTON_STOP_MM = 1e-9


@dataclass(frozen=True)
class ErrorStats:
    """A spline's atlas-side distance from the deformation at held-out points, in millimetres."""

    median_mm: float
    p99_mm: float
    max_mm: float


@dataclass(frozen=True)
class WarpLandmarks:
    """A deformation's landmark pairs, world millimetres before and after it, and the error."""

    source_mm: FloatArray
    target_mm: FloatArray
    error: ErrorStats


@dataclass(frozen=True)
class Samples:
    """File points with their exact pairs, whether each is in the region that matters, and the
    deformation's derivative there (target by source)."""

    points_px: FloatArray
    source_mm: FloatArray
    target_mm: FloatArray
    in_region: BoolArray
    stretch: FloatArray


@dataclass(frozen=True)
class Pairs:
    """Landmark pairs: file points, their ``source_mm`` before the map and ``target_mm`` after."""

    points_px: FloatArray
    source_mm: FloatArray
    target_mm: FloatArray

    def joined(self, other: Pairs) -> Pairs:
        """These pairs followed by *other*."""
        return Pairs(
            np.vstack((self.points_px, other.points_px)),
            np.vstack((self.source_mm, other.source_mm)),
            np.vstack((self.target_mm, other.target_mm)),
        )

    def subset(self, kept: BoolArray) -> Pairs:
        """The pairs *kept* marks, in order."""
        return Pairs(self.points_px[kept], self.source_mm[kept], self.target_mm[kept])


@dataclass(frozen=True)
class _WorldMap:
    """The deformation as world-millimetre pairs of file points."""

    frame: SectionFrame
    record: DeformableRecord
    file_to_world: FloatArray
    native_to_world: FloatArray

    def pairs(self, points_px: FloatArray) -> tuple[FloatArray, FloatArray]:
        native = self.warped_native(points_px)
        return _apply(self.file_to_world, points_px), _apply(self.native_to_world, native)

    def pairs_at(self, points_px: FloatArray) -> Pairs:
        source, target = self.pairs(points_px)
        return Pairs(points_px, source, target)

    @cached_property
    def file_to_native(self) -> Transform:
        """File pixels to native atlas-plane pixels through the deformation, built once."""
        return self.frame.to_native(self.record, with_inverse=False) @ AffineTransform(
            self.frame.grid().affine
        )

    def warped_native(self, points_px: FloatArray) -> FloatArray:
        return self.file_to_native.transform_points(points_px)

    def stretch(self, points_px: FloatArray) -> FloatArray:
        """The deformation's target differentiated by its source (central differences)."""
        fit_px = self.frame.file_size[0] / max(1, self.record.section_size[0])
        epsilon = 0.25 * max(float(fit_px), 1e-3)
        source_columns: list[FloatArray] = []
        target_columns: list[FloatArray] = []
        for axis in (np.array([epsilon, 0.0]), np.array([0.0, epsilon])):
            source_ahead, target_ahead = self.pairs(points_px + axis)
            source_behind, target_behind = self.pairs(points_px - axis)
            source_columns.append(source_ahead - source_behind)
            target_columns.append(target_ahead - target_behind)
        per_source = np.linalg.inv(np.stack(source_columns, axis=2))
        return np.stack(target_columns, axis=2) @ per_source

    def in_overlap(self, points_px: FloatArray) -> BoolArray:
        """The points inside the record's footprint or carried into the atlas brain."""
        footprint = np.asarray(self.record.footprint, dtype=bool)
        fixed_size = (footprint.shape[1], footprint.shape[0])
        to_px = 1.0 / self.frame.spacing_mm
        to_footprint = (
            pixel_center_map(self.frame.fixed_size, fixed_size)
            @ np.diag([to_px, to_px, 1.0])
            @ self.frame.grid().affine
        )
        pixel = np.rint(_apply(to_footprint, points_px)).astype(np.int64)
        column, row = pixel[:, 0], pixel[:, 1]
        inside = (column >= 0) & (column < fixed_size[0]) & (row >= 0) & (row < fixed_size[1])
        on_footprint = np.zeros(len(points_px), dtype=bool)
        on_footprint[inside] = footprint[row[inside], column[inside]]
        labels = self.frame.plane.values(self.warped_native(points_px), order=0, fill=0)
        return on_footprint | (np.asarray(labels).reshape(-1) != 0)


def world_landmarks(
    frame: SectionFrame,
    record: DeformableRecord,
    file_to_world: FloatArray,
    native_to_world: FloatArray,
    *,
    tolerance_mm: float = GROWTH.tolerance_mm,
) -> WarpLandmarks:
    """The landmark pairs of *record* in the world frame *file_to_world* and *native_to_world*
    (3x3 from file and native atlas-plane pixels), within *tolerance_mm* where they can be;
    ``ValueError`` when every placement folds."""
    exact = _WorldMap(
        frame,
        record,
        np.asarray(file_to_world, dtype=np.float64),
        np.asarray(native_to_world, dtype=np.float64),
    )
    step_px = max(frame.file_size) / GROWTH.search_side
    search, region = _samples(exact, step_px, step_px)
    probes, _ = _samples(exact, 2.0 * step_px, step_px, region=region)
    pairs = _adaptive(exact, search, step_px, tolerance_mm) or _even_grid(exact, search)
    error = accuracy(pullback(pairs.source_mm, pairs.target_mm), probes)
    logger.info(
        "ABBA warp of %s: %d pairs over the %s, %.1f um from the deformation at the median, "
        "%.1f um at 99%% and %.1f um at most",
        frame.section_id,
        len(pairs.source_mm),
        region,
        error.median_mm * 1000,
        error.p99_mm * 1000,
        error.max_mm * 1000,
    )
    return WarpLandmarks(pairs.source_mm, pairs.target_mm, error)


def _apply(matrix: FloatArray, points: FloatArray) -> FloatArray:
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _samples(
    exact: _WorldMap, step_px: float, first_px: float, *, region: str | None = None
) -> tuple[Samples, str]:
    """The deformation on a lattice of file points, and the region: the atlas overlap when it
    holds enough of the file, else the whole file."""
    size = exact.frame.file_size
    xs = np.arange(-0.5 + first_px, size[0] - 0.5, step_px)
    ys = np.arange(-0.5 + first_px, size[1] - 0.5, step_px)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel())).astype(np.float64)
    source, target = exact.pairs(points)
    overlap = exact.in_overlap(points)
    if region is None:
        enough = float(np.mean(overlap)) >= GROWTH.min_region_fraction
        region = "atlas overlap" if enough else "whole snapshot"
    inside = overlap if region == "atlas overlap" else np.ones(len(points), dtype=bool)
    return Samples(points, source, target, inside, exact.stretch(points)), region


def _adaptive(
    exact: _WorldMap, search: Samples, step_px: float, tolerance_mm: float
) -> Pairs | None:
    """The pairs grown from the first start whose spline does not fold."""
    for count in (GROWTH.start_points, GROWTH.small_start_points):
        start = _start(exact.frame.file_size, search, count)
        grown = refine(exact.pairs_at(start), exact, search, step_px, tolerance_mm)
        if grown is not None:
            return grown
    return None


def _start(size: tuple[int, int], search: Samples, count: int) -> FloatArray:
    """The start's file points: an even grid over the region and a frame outside it."""
    inside = search.points_px[search.in_region]
    x_low, x_high = _padded(inside[:, 0], size[0])
    y_low, y_high = _padded(inside[:, 1], size[1])
    width, height = x_high - x_low, y_high - y_low
    columns = max(2, round(math.sqrt(count * width / height)))
    rows = max(2, round(count / columns))
    box = _even((x_low, x_high), (y_low, y_high), columns, rows)
    spacing = max(width / (columns - 1), height / (rows - 1))
    frame = _even(*_snapshot(size), GROWTH.frame_side, GROWTH.frame_side)
    outside_x = np.maximum(x_low - frame[:, 0], frame[:, 0] - x_high)
    outside_y = np.maximum(y_low - frame[:, 1], frame[:, 1] - y_high)
    return np.vstack((box, frame[np.maximum(outside_x, outside_y) > spacing]))


def _padded(values: FloatArray, length: int) -> tuple[float, float]:
    low, high = float(np.min(values)), float(np.max(values))
    margin = GROWTH.start_margin * (high - low)
    return max(low - margin, -0.5), min(high + margin, length - 0.5)


def _snapshot(size: tuple[int, int]) -> tuple[tuple[float, float], tuple[float, float]]:
    return (-0.5, size[0] - 0.5), (-0.5, size[1] - 0.5)


def _even(
    x_span: tuple[float, float], y_span: tuple[float, float], columns: int, rows: int
) -> FloatArray:
    grid_x, grid_y = np.meshgrid(
        np.linspace(x_span[0], x_span[1], columns), np.linspace(y_span[0], y_span[1], rows)
    )
    return np.column_stack((grid_x.ravel(), grid_y.ravel())).astype(np.float64)


def _even_grid(exact: _WorldMap, search: Samples) -> Pairs:
    """The largest even grid over the file whose spline does not fold."""
    snapshot = _snapshot(exact.frame.file_size)
    for side in GROWTH.grid_sides:
        grid = exact.pairs_at(_even(*snapshot, side, side))
        try:
            kernel = pullback(grid.source_mm, grid.target_mm)
        except ValueError:
            continue
        if not np.any(folded_at(kernel, search.target_mm)):
            return grid
    side = GROWTH.grid_sides[0]
    raise ValueError(
        f"the deformation's thin-plate spline folds at every start and every grid up to "
        f"{side}x{side} points"
    )


def pullback(source_mm: FloatArray, target_mm: FloatArray) -> ThinPlateKernel:
    """The interpolating spline from targets to sources (the pull-back a resampler uses)."""
    return ThinPlateKernel(target_mm, source_mm, max_points=len(source_mm))


def determinants(matrices: FloatArray) -> FloatArray:
    """The determinant of each of N 2-by-2 *matrices*."""
    return matrices[:, 0, 0] * matrices[:, 1, 1] - matrices[:, 0, 1] * matrices[:, 1, 0]


def folded_at(kernel: ThinPlateKernel, target_mm: FloatArray) -> BoolArray:
    """Where the pull-back's Jacobian at *target_mm* is at most :data:`MIN_JACOBIAN`."""
    determinant = determinants(kernel.jacobian(target_mm))
    return ~np.isfinite(determinant) | (determinant <= MIN_JACOBIAN)


def _lengths(vectors: FloatArray) -> FloatArray:
    return np.hypot(vectors[:, 0], vectors[:, 1])


def refine(
    start: Pairs, exact: _WorldMap, search: Samples, step_px: float, tolerance_mm: float
) -> Pairs | None:
    """*start* grown in rounds where the spline errs most on *search*'s region, until it is
    within *tolerance_mm* or holds :data:`MAX_POINTS` pairs, each round's folding pairs dropped;
    None when the start's spline cannot be built or folds."""
    min_gap_px = GROWTH.min_gap_steps * step_px
    try:
        kernel = pullback(start.source_mm, start.target_mm)
    except ValueError:
        return None
    checked = _refined(exact, search, step_px)
    jacobian = determinants(kernel.jacobian(checked.target_mm))
    if np.any(~np.isfinite(jacobian) | (jacobian <= MIN_JACOBIAN)):
        return None
    watched = jacobian < GROWTH.watch_fraction * float(np.median(jacobian))
    history = [(start, kernel)]
    current = start
    candidates = search.points_px[search.in_region]
    blocked = np.zeros(len(candidates), dtype=bool)
    error = _atlas_error(kernel, search)
    while len(current.points_px) < MAX_POINTS and np.max(error) > tolerance_mm:
        count = min(GROWTH.batch, MAX_POINTS - len(current.points_px))
        order = np.argsort(-error, kind="stable")
        batch = _batch(candidates, order, blocked, current.points_px, step_px, count)
        if len(batch) == 0:
            break
        added = exact.pairs_at(candidates[batch])
        stretch = search.stretch[search.in_region][batch]
        nearby = _near(checked.points_px, added.points_px, GROWTH.near_gaps * min_gap_px)
        grown, kernel_or_none, dropped_px = _grow(
            current, added, stretch, exact, checked.subset(nearby | watched), min_gap_px
        )
        blocked |= _near(candidates, dropped_px, GROWTH.block_gaps * min_gap_px)
        if kernel_or_none is not None:
            current, kernel = grown, kernel_or_none
            history.append((current, kernel))
            error = _atlas_error(kernel, search)
    for pairs, held in reversed(history[1:]):
        if not np.any(folded_at(held, checked.target_mm)):
            return pairs
    return history[0][0]


def _grow(
    current: Pairs,
    added: Pairs,
    stretch: FloatArray,
    exact: _WorldMap,
    checked: Pairs,
    min_gap_px: float,
) -> tuple[Pairs, ThinPlateKernel | None, FloatArray]:
    """*current* with the *added* pairs that do not make it fold, its spline (None when every
    one does) and the file points dropped."""
    local = exact.pairs_at(_around(added.points_px, stretch, min_gap_px))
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
            return trial, kernel, added.points_px[~kept]
        near = kept & _near(added.points_px, folds, GROWTH.block_gaps * min_gap_px)
        kept &= ~(near if near.any() else kept)
    return current, None, added.points_px


def _around(points_px: FloatArray, stretch: FloatArray, gap_px: float) -> FloatArray:
    """A fine square lattice around each point, finer where the deformation stretches."""
    factors = _refinement(stretch)
    lattices: list[FloatArray] = [np.empty((0, 2))]
    for factor in cast("list[int]", np.unique(factors).tolist()):
        span = GROWTH.local_span * gap_px
        square = _square(np.linspace(-span, span, (GROWTH.local_side - 1) * factor + 1))
        centres = points_px[factors == factor]
        lattices.append((centres[:, None, :] + square[None]).reshape(-1, 2))
    return np.vstack(lattices)


def _refined(exact: _WorldMap, search: Samples, step_px: float) -> Pairs:
    """Fold-check points spread over each search point's cell, finer where it stretches."""
    factors = _refinement(search.stretch)
    lattices = [search.points_px[factors == 1]]
    for factor in cast("list[int]", np.unique(factors[factors > 1]).tolist()):
        square = _square(((np.arange(factor) + 0.5) / factor - 0.5) * step_px)
        centres = search.points_px[factors == factor]
        lattices.append((centres[:, None, :] + square[None]).reshape(-1, 2))
    return exact.pairs_at(np.vstack(lattices))


def _refinement(stretch: FloatArray) -> NDArray[np.int64]:
    """The refinement per side a stretch asks for: its largest singular value, 1 to
    ``max_refine``."""
    flat = stretch.reshape(-1, 4)
    squares = flat * flat
    frobenius = squares[:, 0] + squares[:, 1] + squares[:, 2] + squares[:, 3]
    determinant = determinants(stretch)
    spread = np.sqrt(np.maximum(frobenius**2 - 4.0 * determinant**2, 0.0))
    largest = np.sqrt(0.5 * (frobenius + spread))
    factors = np.ceil(np.nan_to_num(largest, nan=GROWTH.max_refine))
    return np.clip(factors, 1, GROWTH.max_refine).astype(np.int64)


def _square(offsets: FloatArray) -> FloatArray:
    grid_x, grid_y = np.meshgrid(offsets, offsets)
    return np.column_stack((grid_x.ravel(), grid_y.ravel()))


def _near(candidates_px: FloatArray, centres_px: FloatArray, radius_px: float) -> BoolArray:
    """The candidates within *radius_px* of any centre."""
    if len(centres_px) == 0:
        return np.zeros(len(candidates_px), dtype=bool)
    return _nearest(candidates_px, centres_px) <= radius_px


def _nearest(points_px: FloatArray, centres_px: FloatArray) -> FloatArray:
    distances, _index = KDTree(centres_px).query(points_px)
    return np.asarray(distances, dtype=np.float64)


def _batch(
    candidates_px: FloatArray,
    order: NDArray[np.intp],
    blocked: BoolArray,
    points_px: FloatArray,
    step_px: float,
    count: int,
) -> NDArray[np.intp]:
    """Up to *count* candidates in *order*, apart from the pairs and from each other."""
    gap = _nearest(candidates_px, points_px)
    eligible = order[~blocked[order] & (gap[order] > GROWTH.min_gap_steps * step_px)]
    batch: list[int] = []
    for index in cast("list[int]", eligible.tolist()):
        if batch:
            apart = _lengths(candidates_px[batch] - candidates_px[index : index + 1])
            if np.min(apart) <= GROWTH.batch_gap_steps * step_px:
                continue
        batch.append(index)
        if len(batch) == count:
            break
    return np.asarray(batch, dtype=np.intp)


def _atlas_error(kernel: ThinPlateKernel, search: Samples) -> FloatArray:
    """The atlas-side error at the search region's points, carried from the section side."""
    inside = search.in_region
    section = kernel.forward(search.target_mm[inside]) - search.source_mm[inside]
    stretch = search.stretch[inside]
    return _lengths(stretch[:, :, 0] * section[:, :1] + stretch[:, :, 1] * section[:, 1:])


def accuracy(kernel: ThinPlateKernel, probes: Samples) -> ErrorStats:
    """The pull-back's atlas-side distance from the deformation at the held-out *probes* in
    their region (at least the section-side one where Newton's method does not converge)."""
    inside = probes.in_region
    source, target = probes.source_mm[inside], probes.target_mm[inside]
    section = _lengths(kernel.forward(target) - source)
    landed = target.copy()
    step_mm = np.full(len(landed), np.inf)
    for _ in range(NEWTON_STEPS):
        residual = kernel.forward(landed) - source
        step = cast("FloatArray", np.linalg.solve(kernel.jacobian(landed), residual[..., None]))
        landed -= step[..., 0]
        step_mm = _lengths(step[..., 0])
        if np.max(step_mm) < NEWTON_STOP_MM:
            break
    converged = (_lengths(kernel.forward(landed) - source) < 1e-6) & np.isfinite(step_mm)
    atlas = _lengths(landed - target)
    atlas[~converged] = np.maximum(atlas[~converged], section[~converged])
    if len(atlas) == 0:
        return ErrorStats(0.0, 0.0, 0.0)
    return ErrorStats(
        median_mm=float(np.percentile(atlas, 50)),
        p99_mm=float(np.percentile(atlas, 99)),
        max_mm=float(np.max(atlas)),
    )
