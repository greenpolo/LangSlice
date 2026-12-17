"""A section's atlas region borders as the run viewer draws them: vector rings in display pixels.

The labels come from LangSlice's own placement of the section (its frame, and its warp when one
is applied) on a grid of the image file about a third of an atlas voxel a pixel. Each grid point
takes the region with the most weight among the 4 x 4 atlas voxels around it, weighted by a
narrow Gaussian of the distance, rather than the one nearest voxel: the borders follow the
atlas's regions without the staircase of its voxels, which shows as soon as a slide is zoomed
past the atlas's resolution, and the regions still tile the section. Each region's
pixels are contoured with marching squares at iso 0.5 on the mask padded by one empty pixel,
so the line runs through the midpoints between inside and outside pixels and two neighbouring
regions trace the very same line. Only exactly collinear points are dropped.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from skimage import measure

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.geometry.transforms import AffineTransform

if TYPE_CHECKING:
    from langslice.core.atlas.ontology import Ontology
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord


@dataclass(frozen=True)
class Outlines:
    """How rings are traced: the label grid holds ``grid_px_per_voxel`` pixels per atlas
    voxel along each axis, never finer than the file and at most ``max_grid_px`` on its long
    edge; rings of fewer than ``min_points`` points or smaller than ``min_area_px`` grid pixels
    are left out; coordinates are whole multiples of ``unit`` display pixels, each point
    stored as its step from the one before (a ring of small integers deflates to about a
    quarter of its decimal coordinates). ``smooth_voxels`` is the
    Gaussian's width in atlas voxels that weighs the voxels around a grid point (small enough
    that a region one voxel wide keeps its voxels); ``chunk_points`` how many grid points are
    weighed at once, and ``block_rows`` how many rows of the label grid are placed at once."""

    grid_px_per_voxel: float = 3.0
    smooth_voxels: float = 0.7
    chunk_points: int = 65536
    block_rows: int = 256
    max_grid_px: int = 4096
    min_points: int = 3
    min_area_px: float = 2.0
    unit: float = 0.25


OUTLINES = Outlines()


@dataclass(frozen=True)
class DetailLevel:
    """A detail level: every region drawn as its ancestor at ontology ``depth`` (the regions
    themselves when ``depth`` is None)."""

    key: str
    label: str
    depth: int | None


@dataclass(frozen=True)
class DetailWords:
    """The detail levels' names, coarse to fine, and the most levels kept."""

    coarse: tuple[str, ...] = (
        "Brain divisions",
        "Major divisions",
        "Divisions",
        "Areas",
        "Subareas",
    )
    finest: str = "All regions"
    most: int = 6


DETAIL_WORDS = DetailWords()


def at_depth(ontology: Ontology, sid: int, depth: int | None) -> int:
    """*sid* drawn at *depth*: itself when it lies no deeper, else its ancestor there; 0 for
    an id the ontology does not hold."""
    if sid not in ontology:
        return 0
    if depth is None or ontology.depth[sid] <= depth:
        return sid
    for up in ontology.ancestors(sid):
        if ontology.depth[up] == depth:
            return up
    return sid


def _same_partition(coarse: Sequence[int], fine: Sequence[int]) -> bool:
    pairs = set(zip(coarse, fine, strict=True))
    return len(pairs) == len(set(coarse)) == len(set(fine))


def detail_levels(ontology: Ontology) -> list[DetailLevel]:
    """The detail levels of the atlas, coarse to fine, ending with every region: each depth
    whose drawing of the atlas's annotated ids differs from the next finer level kept, the
    root's left out (every level draws the brain's outline), at most :data:`DETAIL_WORDS`
    ``most`` spread from the coarsest to the finest."""
    ids = sorted(int(sid) for sid in ontology.referenced if int(sid) in ontology)
    if not ids:
        ids = sorted(int(sid) for sid in ontology.order)
    finer = [at_depth(ontology, sid, None) for sid in ids]
    deepest = max((ontology.depth[sid] for sid in ids), default=0)
    depths: list[int] = []
    for depth in range(deepest - 1, 0, -1):
        drawn = [at_depth(ontology, sid, depth) for sid in ids]
        if not _same_partition(drawn, finer):
            depths.append(depth)
            finer = drawn
    depths.reverse()
    room = DETAIL_WORDS.most - 1
    if len(depths) > room:
        picks = np.unique(np.rint(np.linspace(0, len(depths) - 1, room)).astype(int))
        depths = [depths[int(index)] for index in picks]
    levels = [
        DetailLevel(f"d{depth}", DETAIL_WORDS.coarse[index], depth)
        for index, depth in enumerate(depths)
    ]
    return [*levels, DetailLevel("leaf", DETAIL_WORDS.finest, None)]


@dataclass(frozen=True)
class LabelGrid:
    """A section's atlas ids on a grid of its image file and the animal's left hemisphere:
    ``labels`` (rows, cols) uint32, 0 outside the atlas; ``left`` bool; ``size`` the grid's
    ``(width, height)``."""

    labels: np.ndarray
    left: np.ndarray
    size: tuple[int, int]

    def to_file(self, file_size: tuple[int, int]) -> np.ndarray:
        """3x3 on ``[x, y, 1]``: a grid pixel centre ``(col, row)`` to continuous file
        coordinates (pixel ``(i, j)`` covering ``[i, i + 1) x [j, j + 1)``)."""
        sx = file_size[0] / float(self.size[0])
        sy = file_size[1] / float(self.size[1])
        return np.array([[sx, 0.0, 0.5 * sx], [0.0, sy, 0.5 * sy], [0.0, 0.0, 1.0]])


def grid_size(frame: SectionFrame) -> tuple[int, int]:
    """The label grid's ``(width, height)`` for *frame*'s file (:class:`Outlines`)."""
    voxel_um = min(float(value) for value in frame.atlas["resolution_um"])
    target_um = voxel_um / OUTLINES.grid_px_per_voxel
    scale = min(1.0, frame.file_um_per_px / target_um)
    width = max(1, round(frame.file_size[0] * scale))
    height = max(1, round(frame.file_size[1] * scale))
    longest = max(width, height)
    if longest > OUTLINES.max_grid_px:
        shrink = OUTLINES.max_grid_px / float(longest)
        width, height = max(1, round(width * shrink)), max(1, round(height * shrink))
    return width, height


def label_grid(atlas: object, frame: SectionFrame, warp: DeformableRecord | None) -> LabelGrid:
    """The section's labels and left hemisphere on its :func:`grid_size` grid, placed by its
    frame and through *warp* when given, as :func:`~langslice.core.maps.section_maps.section_maps`
    places them."""
    width, height = grid_size(frame)
    grid = frame.grid((width, height))
    to_native = frame.to_native(warp) @ AffineTransform(grid.affine)
    resolution = np.asarray(frame.atlas["resolution_um"], dtype=np.float64)
    hemispheres = AtlasPlanes.at(atlas, "coronal", 0.0)
    labels = np.zeros((height, width), dtype=np.uint32)
    left = np.zeros((height, width), dtype=bool)
    for r0 in range(0, height, OUTLINES.block_rows):
        r1 = min(height, r0 + OUTLINES.block_rows)
        native = to_native.transform_points(grid.index_grid(r0, r1))
        um, ids = frame.place(native)
        ids = np.where(ids > 0, smooth_ids(frame.plane.array, native), 0)
        labels[r0:r1] = ids
        inside = ids > 0
        if inside.any():
            rows = left[r0:r1]
            rows[inside] = hemispheres.left_of_voxels((um[inside] / resolution).T)
    return LabelGrid(labels, left, (width, height))


def smooth_ids(annotation: np.ndarray, native: np.ndarray) -> np.ndarray:
    """The region of each native plane point ``(..., 2)`` (``(col, row)`` on *annotation*): the
    id with the most Gaussian weight among the 4 x 4 voxels around it (:class:`Outlines`)."""
    shape = native.shape[:-1]
    points = native.reshape(-1, 2)
    rows, cols = annotation.shape[:2]
    steps = np.arange(-1, 3)
    out = np.zeros(len(points), dtype=np.uint32)
    spread = 2.0 * OUTLINES.smooth_voxels**2
    for start in range(0, len(points), OUTLINES.chunk_points):
        chunk = points[start : start + OUTLINES.chunk_points]
        base = np.floor(chunk)
        col = (base[:, 0, None] + steps[None, :]).astype(np.int64)
        row = (base[:, 1, None] + steps[None, :]).astype(np.int64)
        near_col = (col - chunk[:, 0, None]) ** 2
        near_row = (row - chunk[:, 1, None]) ** 2
        weight = np.exp(-(near_row[:, :, None] + near_col[:, None, :]) / spread).reshape(-1, 16)
        on_plane = ((row >= 0) & (row < rows))[:, :, None] & ((col >= 0) & (col < cols))[:, None, :]
        ids = annotation[
            np.clip(row, 0, rows - 1)[:, :, None], np.clip(col, 0, cols - 1)[:, None, :]
        ]
        ids = np.where(on_plane, ids, 0).reshape(-1, 16)
        same = ids[:, :, None] == ids[:, None, :]
        score = np.einsum("nij,nj->ni", same, weight)
        out[start : start + len(chunk)] = ids[np.arange(len(chunk)), np.argmax(score, axis=1)]
    return out.reshape(shape)


def _kept_points(ring: np.ndarray) -> np.ndarray:
    """*ring* without the points exactly on the line through their neighbours."""
    before = np.roll(ring, 1, axis=0)
    after = np.roll(ring, -1, axis=0)
    cross = (ring[:, 0] - before[:, 0]) * (after[:, 1] - ring[:, 1]) - (
        ring[:, 1] - before[:, 1]
    ) * (after[:, 0] - ring[:, 0])
    return ring[cross != 0]


def _area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def mask_rings(
    mask: np.ndarray, offset: tuple[int, int], to_display: np.ndarray
) -> list[list[int]]:
    """The rings of *mask* (a crop of the grid whose top-left pixel is grid ``offset`` ``(row,
    col)``), in display coordinates (*to_display*, 3x3 from a grid pixel centre ``[col, row,
    1]``), each a flat ``[x0, y0, x1 - x0, y1 - y0, ...]`` list in ``OUTLINES.unit`` pixels
    (:func:`ring_points` reads one back)."""
    padded = np.pad(mask.astype(np.float32), 1)
    rings: list[list[int]] = []
    for contour in measure.find_contours(padded, 0.5):
        points = contour[:-1] if np.array_equal(contour[0], contour[-1]) else contour
        if len(points) < OUTLINES.min_points:
            continue
        points = _kept_points(points)
        if len(points) < OUTLINES.min_points or _area(points) < OUTLINES.min_area_px:
            continue
        cols = points[:, 1] + (offset[1] - 1)
        rows = points[:, 0] + (offset[0] - 1)
        shown = to_display @ np.vstack([cols, rows, np.ones_like(cols)])
        steps = np.round(shown[:2].T / OUTLINES.unit).astype(np.int64)
        steps[1:] = np.diff(steps, axis=0)
        rings.append([int(value) for value in steps.ravel()])
    return rings


def ring_points(ring: list[int], unit: float) -> np.ndarray:
    """A stored ring's points, ``(n, 2)`` display pixels: the running sum of its steps."""
    return np.cumsum(np.asarray(ring, dtype=np.int64).reshape(-1, 2), axis=0) * unit


@dataclass
class Traced:
    """One layer of a section: per detail level ``[[id, [ring, ...]], ...]``, the left
    hemisphere's rings, and every id drawn."""

    levels: list[list[list[object]]] = field(default_factory=list[list[list[object]]])
    left: list[list[int]] = field(default_factory=list[list[int]])
    drawn: set[int] = field(default_factory=set[int])


def trace(
    ontology: Ontology,
    grid: LabelGrid,
    levels: Iterable[DetailLevel],
    to_display: np.ndarray,
) -> Traced:
    """Every detail level's region rings of *grid*, and its left hemisphere's, in display
    coordinates (*to_display*, 3x3 from a grid pixel centre ``[col, row, 1]``)."""
    present, inverse = np.unique(grid.labels, return_inverse=True)
    inverse = inverse.reshape(grid.labels.shape)
    traced = Traced()
    for level in levels:
        drawn = np.array([at_depth(ontology, int(sid), level.depth) for sid in present])
        ids, index = np.unique(drawn, return_inverse=True)
        numbered = (index + 1)[inverse].astype(np.int32)
        regions: list[list[object]] = []
        for number, box in enumerate(ndimage.find_objects(numbered), start=1):
            sid = int(ids[number - 1])
            if sid == 0 or box is None:
                continue
            rings = mask_rings(numbered[box] == number, (box[0].start, box[1].start), to_display)
            if rings:
                regions.append([sid, rings])
                traced.drawn.add(sid)
        traced.levels.append(regions)
    inside = grid.left & (grid.labels > 0)
    traced.left = mask_rings(inside, (0, 0), to_display)
    return traced
