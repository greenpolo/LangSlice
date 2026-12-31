"""A section's atlas region borders as the run viewer draws them: vector rings in display pixels.

The labels come from LangSlice's own placement of the section (its frame, and its warp when one
is applied) on a grid of the image file about a third of an atlas voxel a pixel. Each grid point
takes the region with the most weight among the 4 x 4 atlas voxels around it, weighted by a
narrow Gaussian of the distance, rather than the one nearest voxel: the borders follow the
atlas's regions without the staircase of its voxels, which shows as soon as a slide is zoomed
past the atlas's resolution, and the regions still tile the section. Each region's
line runs through the midpoints between its inside and outside pixels (its pixels four-connected,
the outside eight-connected, as marching squares at iso 0.5 draws it), so two neighbouring regions
trace the very same line: OpenCV's ``findContours`` follows it on the mask at doubled resolution
(:func:`_doubled`). Only exactly collinear points are dropped.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy import ndimage

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.maps.section_maps import GridSampler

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


@dataclass(frozen=True)
class _SmoothPrep:
    """Precomputed 4 x 4 neighbourhood views of one annotation plane for :func:`_smooth_points`.

    ``uniform`` marks every ``(row, col)`` whose 4 x 4 window
    ``[row - 1..row + 2, col - 1..col + 2]`` lies inside the plane and holds a single id;
    ``pad_flat`` is the plane padded by ``(1, 2)`` zeros on each axis, with ``offsets`` giving
    the 16 flat indices of a window from ``row * pad_stride + col``.
    """

    annotation: np.ndarray
    uniform: np.ndarray
    pad_flat: np.ndarray
    pad_stride: int
    offsets: np.ndarray

    @classmethod
    def of(cls, annotation: np.ndarray) -> _SmoothPrep:
        rows, cols = annotation.shape[:2]
        uniform = np.zeros((rows, cols), dtype=bool)
        if rows >= 4 and cols >= 4:
            same_row = (
                (annotation[:, :-3] == annotation[:, 1:-2])
                & (annotation[:, :-3] == annotation[:, 2:-1])
                & (annotation[:, :-3] == annotation[:, 3:])
            )
            uniform[1 : rows - 2, 1 : cols - 2] = (
                same_row[:-3]
                & same_row[1:-2]
                & same_row[2:-1]
                & same_row[3:]
                & (annotation[:-3, :-3] == annotation[1:-2, :-3])
                & (annotation[:-3, :-3] == annotation[2:-1, :-3])
                & (annotation[:-3, :-3] == annotation[3:, :-3])
            )
        padded = np.pad(annotation, ((1, 2), (1, 2)), constant_values=0)
        pad_stride = padded.shape[1]
        offsets = (np.arange(4, dtype=np.int64)[:, None] * pad_stride + np.arange(4)).ravel()
        return cls(annotation, uniform, padded.ravel(), pad_stride, offsets)


def _smooth_points(prep: _SmoothPrep, points: np.ndarray) -> np.ndarray:
    """Gaussian-weighted 4 x 4 mode of *prep*'s annotation at ``(n, 2)`` native points."""
    count = len(points)
    out = np.zeros(count, dtype=np.uint32)
    if count == 0:
        return out
    annotation = prep.annotation
    rows, cols = annotation.shape[:2]
    base = np.floor(points)
    base_col = base[:, 0].astype(np.int64)
    base_row = base[:, 1].astype(np.int64)
    in_bounds = (base_row >= 0) & (base_row < rows) & (base_col >= 0) & (base_col < cols)
    is_uniform = np.zeros(count, dtype=bool)
    if in_bounds.any():
        is_uniform[in_bounds] = prep.uniform[base_row[in_bounds], base_col[in_bounds]]
    if is_uniform.any():
        out[is_uniform] = annotation[base_row[is_uniform], base_col[is_uniform]]
    todo = np.flatnonzero(~is_uniform)
    if len(todo) == 0:
        return out

    steps_f = np.arange(-1, 3, dtype=np.float64)
    steps_i = np.arange(-1, 3, dtype=np.int64)
    inv_spread = -1.0 / (2.0 * OUTLINES.smooth_voxels**2)
    pts_todo = points[todo]
    row_todo = base_row[todo]
    col_todo = base_col[todo]
    result = np.empty(len(todo), dtype=np.uint32)
    pad_flat = prep.pad_flat
    pad_stride = prep.pad_stride
    offsets = prep.offsets

    for start in range(0, len(todo), OUTLINES.chunk_points):
        stop = min(len(todo), start + OUTLINES.chunk_points)
        chunk = pts_todo[start:stop]
        c_row = row_todo[start:stop]
        c_col = col_todo[start:stop]
        fx = steps_f[None, :] - (chunk[:, 0] - c_col)[:, None]
        fy = steps_f[None, :] - (chunk[:, 1] - c_row)[:, None]
        wc = np.exp((fx * fx) * inv_spread)
        wr = np.exp((fy * fy) * inv_spread)
        weight = (wr[:, :, None] * wc[:, None, :]).reshape(-1, 16)
        valid = (c_row >= 0) & (c_row < rows) & (c_col >= 0) & (c_col < cols)
        if valid.all():
            ids = pad_flat[(c_row * pad_stride + c_col)[:, None] + offsets[None, :]]
        else:
            col = c_col[:, None] + steps_i[None, :]
            row = c_row[:, None] + steps_i[None, :]
            on_plane = ((row >= 0) & (row < rows))[:, :, None] & ((col >= 0) & (col < cols))[
                :, None, :
            ]
            gathered = annotation[
                np.clip(row, 0, rows - 1)[:, :, None], np.clip(col, 0, cols - 1)[:, None, :]
            ]
            ids = np.where(on_plane, gathered, 0).reshape(-1, 16)

        v0 = ids[:, 0]
        m0 = ids == v0[:, None]
        not0 = ~m0
        all_same = ~not0.any(axis=1)
        out_chunk = np.empty(len(ids), dtype=np.uint32)
        if all_same.any():
            out_chunk[all_same] = v0[all_same]
        varied = ~all_same
        if varied.any():
            ids_v = ids[varied]
            w_v = weight[varied]
            v0_v = v0[varied]
            m0_v = m0[varied]
            not0_v = not0[varied]
            v1_v = ids_v[np.arange(len(ids_v)), np.argmax(not0_v, axis=1)]
            m1_v = ids_v == v1_v[:, None]
            rem = not0_v & ~m1_v
            is_two = ~rem.any(axis=1)
            out_v = np.empty(len(ids_v), dtype=np.uint32)
            if is_two.any():
                w2 = w_v[is_two]
                s0 = np.einsum("ij,ij->i", m0_v[is_two], w2)
                s1 = np.einsum("ij,ij->i", m1_v[is_two], w2)
                out_v[is_two] = np.where(s0 >= s1, v0_v[is_two], v1_v[is_two])
            more = ~is_two
            if more.any():
                ids_m = ids_v[more]
                w_m = w_v[more]
                m0_m = m0_v[more]
                m1_m = m1_v[more]
                rem_m = rem[more]
                v0_m = v0_v[more]
                v1_m = v1_v[more]
                v2_m = ids_m[np.arange(len(ids_m)), np.argmax(rem_m, axis=1)]
                m2_m = ids_m == v2_m[:, None]
                is_three = ~(rem_m & ~m2_m).any(axis=1)
                out_m = np.empty(len(ids_m), dtype=np.uint32)
                if is_three.any():
                    w3 = w_m[is_three]
                    s0 = np.einsum("ij,ij->i", m0_m[is_three], w3)
                    s1 = np.einsum("ij,ij->i", m1_m[is_three], w3)
                    s2 = np.einsum("ij,ij->i", m2_m[is_three], w3)
                    best = np.where(s0 >= s1, v0_m[is_three], v1_m[is_three])
                    best_score = np.maximum(s0, s1)
                    out_m[is_three] = np.where(best_score >= s2, best, v2_m[is_three])
                four_plus = ~is_three
                if four_plus.any():
                    im = ids_m[four_plus]
                    wm = w_m[four_plus]
                    same = im[:, :, None] == im[:, None, :]
                    score = np.einsum("nij,nj->ni", same, wm)
                    out_m[four_plus] = im[np.arange(len(im)), np.argmax(score, axis=1)]
                out_v[more] = out_m
            out_chunk[varied] = out_v
        result[start:stop] = out_chunk

    out[todo] = result
    return out


def label_grid(atlas: object, frame: SectionFrame, warp: DeformableRecord | None) -> LabelGrid:
    """The section's labels and left hemisphere on its :func:`grid_size` grid, placed by its
    frame and through *warp* when given, as :func:`~langslice.core.maps.section_maps.section_maps`
    places them."""
    width, height = grid_size(frame)
    sampler = GridSampler(frame, warp, (width, height))
    resolution = np.asarray(frame.atlas["resolution_um"], dtype=np.float64)
    hemispheres = AtlasPlanes.at(atlas, "coronal", 0.0)
    prep = _SmoothPrep.of(frame.plane.array)
    labels = np.zeros((height, width), dtype=np.uint32)
    left = np.zeros((height, width), dtype=bool)
    for r0 in range(0, height, OUTLINES.block_rows):
        r1 = min(height, r0 + OUTLINES.block_rows)
        native = sampler.native(r0, r1, 0, width)
        um, ids = frame.place(native)
        inside = ids > 0
        if inside.any():
            ids[inside] = _smooth_points(prep, native[inside])
            labels[r0:r1] = ids
            inside = ids > 0
            if inside.any():
                rows = left[r0:r1]
                rows[inside] = hemispheres.left_of_voxels((um[inside] / resolution).T)
    return LabelGrid(labels, left, (width, height))


def _doubled(mask: np.ndarray) -> np.ndarray:
    """*mask* padded by one empty pixel, as a grid of twice its resolution plus a border, set
    where the region's line runs or outside it: a pixel's own place, set when it is outside; the
    midpoint between two neighbours, set unless both are inside; the centre of four pixels, set
    unless three or four are inside (two inside on a diagonal leave it outside, so the outside is
    eight-connected). Every border of the set part but its outermost is then one of the region's
    lines through the midpoints, in doubled coordinates of the padded mask plus one."""
    padded = np.pad(mask.astype(bool), 1)
    height, width = padded.shape
    doubled = np.zeros((2 * height + 1, 2 * width + 1), dtype=np.uint8)
    places = doubled[1:-1, 1:-1]
    places[0::2, 0::2] = ~padded
    places[0::2, 1::2] = ~(padded[:, :-1] & padded[:, 1:])
    places[1::2, 0::2] = ~(padded[:-1] & padded[1:])
    inside = padded[:-1, :-1].astype(np.uint8) + padded[:-1, 1:] + padded[1:, :-1] + padded[1:, 1:]
    places[1::2, 1::2] = inside <= 2
    return doubled


def _stored(points: np.ndarray, offset: tuple[int, int], to_display: np.ndarray) -> list[int]:
    """One traced line (``(n, 2)`` doubled ``x, y`` of the padded mask) as a stored ring, or an
    empty list when it is under :data:`OUTLINES`' ``min_points`` or ``min_area_px``."""
    pc = points[:, 0]
    pr = points[:, 1]
    keep = (pr - np.roll(pr, 1)) * (np.roll(pc, -1) - pc) != (pc - np.roll(pc, 1)) * (
        np.roll(pr, -1) - pr
    )
    pr = pr[keep]
    pc = pc[keep]
    if len(pr) < OUTLINES.min_points:
        return []
    area8 = abs(int(np.dot(pr, np.roll(pc, -1)) - np.dot(pc, np.roll(pr, -1))))
    if area8 < OUTLINES.min_area_px * 8.0:
        return []
    cols = pc * 0.5 + (offset[1] - 1.0)
    rows = pr * 0.5 + (offset[0] - 1.0)
    affine = to_display
    steps = np.empty((len(pr), 2), dtype=np.int64)
    steps[:, 0] = np.round(
        (affine[0, 0] * cols + affine[0, 1] * rows + affine[0, 2]) / OUTLINES.unit
    )
    steps[:, 1] = np.round(
        (affine[1, 0] * cols + affine[1, 1] * rows + affine[1, 2]) / OUTLINES.unit
    )
    steps[1:] = np.diff(steps, axis=0)
    return steps.ravel().tolist()


def mask_rings(
    mask: np.ndarray, offset: tuple[int, int], to_display: np.ndarray
) -> list[list[int]]:
    """The rings of *mask* (a crop of the grid whose top-left pixel is grid ``offset`` ``(row,
    col)``), in display coordinates (*to_display*, 3x3 from a grid pixel centre ``[col, row,
    1]``), each a flat ``[x0, y0, x1 - x0, y1 - y0, ...]`` list in ``OUTLINES.unit`` pixels
    (:func:`ring_points` reads one back)."""
    contours, hierarchy = cv2.findContours(_doubled(mask), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    rings: list[list[int]] = []
    for contour, link in zip(contours, hierarchy[0].tolist(), strict=True):
        if link[3] == -1:
            continue
        ring = _stored(contour.reshape(-1, 2).astype(np.int64) - 1, offset, to_display)
        if ring:
            rings.append(ring)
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
    coordinates (*to_display*, 3x3 from a grid pixel centre ``[col, row, 1]``). A region is
    traced in its own bounding box, and once for every level that draws the same pixels."""
    flat = grid.labels.ravel()
    present = np.unique(flat[np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])])
    leaf = np.searchsorted(present, grid.labels).astype(np.int32)
    leaf_boxes = [box for box in ndimage.find_objects(leaf + 1) if box is not None]
    ring_cache: dict[tuple[int, ...], list[list[int]]] = {}
    traced = Traced()
    for level in levels:
        drawn = np.array(
            [at_depth(ontology, int(sid), level.depth) for sid in present], dtype=np.uint32
        )
        ids, lut = np.unique(drawn, return_inverse=True)
        regions: list[list[object]] = []
        for index, sid_np in enumerate(ids):
            sid = int(sid_np)
            if sid == 0:
                continue
            members = np.flatnonzero(lut == index)
            key = tuple(members.tolist())
            if key not in ring_cache:
                boxes = [leaf_boxes[member] for member in key]
                rows = slice(min(box[0].start for box in boxes), max(box[0].stop for box in boxes))
                cols = slice(min(box[1].start for box in boxes), max(box[1].stop for box in boxes))
                ring_cache[key] = mask_rings(
                    lut[leaf[rows, cols]] == index, (rows.start, cols.start), to_display
                )
            rings = ring_cache[key]
            if rings:
                regions.append([sid, rings])
                traced.drawn.add(sid)
        traced.levels.append(regions)
    traced.left = mask_rings(grid.left & (grid.labels > 0), (0, 0), to_display)
    return traced
