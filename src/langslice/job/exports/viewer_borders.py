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
class MarchingSquares:
    """Lookup tables for binary marching squares at iso 0.5 with low values fully connected and
    positively oriented.

    Each 2 x 2 cell has a 4-bit code ``(ul << 3) | (ur << 2) | (lr << 1) | ll``. Edges are
    numbered 0 top, 1 right, 2 bottom, 3 left, with midpoint offsets ``edge_dr`` and ``edge_dc``
    in doubled grid coordinates. Saddle codes (5 and 10) emit a second segment after the first.
    """

    seg1_src: np.ndarray = field(
        default_factory=lambda: np.array(
            [-1, 3, 2, 3, 1, 1, 2, 3, 0, 0, 0, 0, 1, 1, 2, -1], dtype=np.int8
        )
    )
    seg1_dst: np.ndarray = field(
        default_factory=lambda: np.array(
            [-1, 2, 1, 1, 0, 0, 0, 0, 3, 2, 3, 1, 3, 2, 3, -1], dtype=np.int8
        )
    )
    seg2_src: np.ndarray = field(
        default_factory=lambda: np.array(
            [-1, -1, -1, -1, -1, 3, -1, -1, -1, -1, 2, -1, -1, -1, -1, -1], dtype=np.int8
        )
    )
    seg2_dst: np.ndarray = field(
        default_factory=lambda: np.array(
            [-1, -1, -1, -1, -1, 2, -1, -1, -1, -1, 1, -1, -1, -1, -1, -1], dtype=np.int8
        )
    )
    edge_dr: np.ndarray = field(default_factory=lambda: np.array([0, 1, 2, 1], dtype=np.int64))
    edge_dc: np.ndarray = field(default_factory=lambda: np.array([1, 2, 1, 0], dtype=np.int64))


MARCHING_SQUARES = MarchingSquares()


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
    grid = frame.grid((width, height))
    to_native = frame.to_native(warp, with_inverse=False) @ AffineTransform(grid.affine)
    resolution = np.asarray(frame.atlas["resolution_um"], dtype=np.float64)
    hemispheres = AtlasPlanes.at(atlas, "coronal", 0.0)
    prep = _SmoothPrep.of(frame.plane.array)
    labels = np.zeros((height, width), dtype=np.uint32)
    left = np.zeros((height, width), dtype=bool)
    for r0 in range(0, height, OUTLINES.block_rows):
        r1 = min(height, r0 + OUTLINES.block_rows)
        native = to_native.transform_points(grid.index_grid(r0, r1))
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


def smooth_ids(annotation: np.ndarray, native: np.ndarray) -> np.ndarray:
    """The region of each native plane point ``(..., 2)`` (``(col, row)`` on *annotation*): the
    id with the most Gaussian weight among the 4 x 4 voxels around it (:class:`Outlines`)."""
    shape = native.shape[:-1]
    prep = _SmoothPrep.of(annotation)
    return _smooth_points(prep, native.reshape(-1, 2)).reshape(shape)


def _emit_segments(
    codes: np.ndarray, r2: np.ndarray, c2: np.ndarray, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Directed edge-midpoint pairs ``(u, v)`` in flat doubled coordinates for *codes*."""
    table = MARCHING_SQUARES
    e_src = table.seg1_src[codes]
    e_dst = table.seg1_dst[codes]
    u1 = (r2 + table.edge_dr[e_src]) * stride + (c2 + table.edge_dc[e_src])
    v1 = (r2 + table.edge_dr[e_dst]) * stride + (c2 + table.edge_dc[e_dst])
    saddles = (codes == 5) | (codes == 10)
    if saddles.any():
        pos = np.flatnonzero(saddles)
        sc = codes[pos]
        sr2 = r2[pos]
        sc2 = c2[pos]
        e2_src = table.seg2_src[sc]
        e2_dst = table.seg2_dst[sc]
        u2 = (sr2 + table.edge_dr[e2_src]) * stride + (sc2 + table.edge_dc[e2_src])
        v2 = (sr2 + table.edge_dr[e2_dst]) * stride + (sc2 + table.edge_dc[e2_dst])
        return np.insert(u1, pos + 1, u2), np.insert(v1, pos + 1, v2)
    return u1, v1


def _trace_cycles(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    stride: int,
    max_node: int,
    offset: tuple[int, int],
    to_display: np.ndarray,
) -> list[list[int]]:
    """Chain directed segments ``(u_arr, v_arr)`` into closed rings in row-major contour order.

    Every midpoint on a zero-padded binary mask has degree 2, so following ``u -> v`` closes each
    simple cycle directly. Starting each cycle at the destination of its last-emitted segment
    matches ``skimage.measure.find_contours``'s ordering and start vertex.
    """
    if len(u_arr) == 0:
        return []
    shift = max(1, int(max_node).bit_length())
    mask_v = (1 << shift) - 1
    u_list: list[int] = u_arr.tolist()
    packed: list[int] = ((np.arange(len(u_arr), dtype=np.int64) << shift) | v_arr).tolist()
    nxt = dict(zip(u_list, packed, strict=True))
    rings: list[list[int]] = []
    off_c = offset[1] - 1.0
    off_r = offset[0] - 1.0
    a00 = float(to_display[0, 0])
    a01 = float(to_display[0, 1])
    a02 = float(to_display[0, 2])
    a10 = float(to_display[1, 0])
    a11 = float(to_display[1, 1])
    a12 = float(to_display[1, 2])
    inv_unit = 1.0 / OUTLINES.unit
    min_points = OUTLINES.min_points
    min_area8 = OUTLINES.min_area_px * 8.0
    for start in u_list:
        first = nxt.pop(start, None)
        if first is None:
            continue
        pts = [start]
        max_i = first >> shift
        cur = first & mask_v
        max_pos = 1
        while cur != start:
            pts.append(cur)
            entry = nxt.pop(cur)
            idx = entry >> shift
            cur = entry & mask_v
            if idx > max_i:
                max_i = idx
                max_pos = len(pts)
        if len(pts) < min_points:
            continue
        if max_pos < len(pts):
            pts = pts[max_pos:] + pts[:max_pos]
        arr = np.asarray(pts, dtype=np.int64)
        pr = arr // stride
        pc = arr % stride
        br = np.roll(pr, 1)
        bc = np.roll(pc, 1)
        ar = np.roll(pr, -1)
        ac = np.roll(pc, -1)
        keep = (pr - br) * (ac - pc) != (pc - bc) * (ar - pr)
        pr = pr[keep]
        pc = pc[keep]
        if len(pr) < min_points:
            continue
        area8 = abs(int(np.dot(pr, np.roll(pc, -1)) - np.dot(pc, np.roll(pr, -1))))
        if area8 < min_area8:
            continue
        cols = pc * 0.5 + off_c
        rows = pr * 0.5 + off_r
        sx = a00 * cols + a01 * rows + a02
        sy = a10 * cols + a11 * rows + a12
        steps = np.empty((len(pr), 2), dtype=np.int64)
        steps[:, 0] = np.round(sx * inv_unit)
        steps[:, 1] = np.round(sy * inv_unit)
        steps[1:] = np.diff(steps, axis=0)
        rings.append(steps.ravel().tolist())
    return rings


def mask_rings(
    mask: np.ndarray, offset: tuple[int, int], to_display: np.ndarray
) -> list[list[int]]:
    """The rings of *mask* (a crop of the grid whose top-left pixel is grid ``offset`` ``(row,
    col)``), in display coordinates (*to_display*, 3x3 from a grid pixel centre ``[col, row,
    1]``), each a flat ``[x0, y0, x1 - x0, y1 - y0, ...]`` list in ``OUTLINES.unit`` pixels
    (:func:`ring_points` reads one back)."""
    height, width = mask.shape
    padded = np.zeros((height + 2, width + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask
    code = (
        (padded[:-1, :-1] << 3) | (padded[:-1, 1:] << 2) | (padded[1:, 1:] << 1) | padded[1:, :-1]
    )
    rows, cols = np.nonzero((code != 0) & (code != 15))
    if len(rows) == 0:
        return []
    stride = 2 * (width + 2)
    u_arr, v_arr = _emit_segments(code[rows, cols], rows * 2, cols * 2, stride)
    return _trace_cycles(u_arr, v_arr, stride, 2 * (height + 2) * stride, offset, to_display)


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
    level_list = list(levels)
    height, width = grid.labels.shape
    stride = 2 * (width + 2)
    max_node = 2 * (height + 2) * stride
    padded = np.zeros((height + 2, width + 2), dtype=np.uint32)
    padded[1:-1, 1:-1] = grid.labels

    ul = padded[:-1, :-1]
    ur = padded[:-1, 1:]
    lr = padded[1:, 1:]
    ll = padded[1:, :-1]
    br, bc = np.nonzero((ul != ur) | (ul != lr) | (ul != ll))
    traced = Traced()
    if len(br) == 0:
        traced.levels = [[] for _ in level_list]
        return traced

    corners = np.stack([ul[br, bc], ur[br, bc], lr[br, bc], ll[br, bc]], axis=1)
    present, inv_corners = np.unique(corners, return_inverse=True)
    inv_corners = inv_corners.reshape(-1, 4)
    p_ul = inv_corners[:, 0]
    p_ur = inv_corners[:, 1]
    p_lr = inv_corners[:, 2]
    p_ll = inv_corners[:, 3]
    r2_all = br * 2
    c2_all = bc * 2

    ring_cache: dict[tuple[int, ...], list[list[int]]] = {}
    for level in level_list:
        drawn = np.array(
            [at_depth(ontology, int(sid), level.depth) for sid in present], dtype=np.uint32
        )
        ids, lut = np.unique(drawn, return_inverse=True)
        l_ul = lut[p_ul]
        l_ur = lut[p_ur]
        l_lr = lut[p_lr]
        l_ll = lut[p_ll]
        ldiff = (l_ul != l_ur) | (l_ul != l_lr) | (l_ul != l_ll)
        if not ldiff.any():
            traced.levels.append([])
            continue
        k_ul = l_ul[ldiff]
        k_ur = l_ur[ldiff]
        k_lr = l_lr[ldiff]
        k_ll = l_ll[ldiff]
        kr2 = r2_all[ldiff]
        kc2 = c2_all[ldiff]

        leaf_groups: dict[int, tuple[int, ...]] = {}
        need_trace = np.zeros(len(ids), dtype=bool)
        for idx_l, sid_np in enumerate(ids):
            if sid_np == 0:
                continue
            key = tuple(np.flatnonzero(lut == idx_l).tolist())
            leaf_groups[idx_l] = key
            if key not in ring_cache:
                need_trace[idx_l] = True

        if need_trace.any():
            m0 = need_trace[k_ul]
            m1 = need_trace[k_ur] & (k_ur != k_ul)
            m2 = need_trace[k_lr] & (k_lr != k_ul) & (k_lr != k_ur)
            m3 = need_trace[k_ll] & (k_ll != k_ul) & (k_ll != k_ur) & (k_ll != k_lr)

            parts_lbl: list[np.ndarray] = []
            parts_pos: list[np.ndarray] = []
            parts_code: list[np.ndarray] = []
            for mask_c, corner_vals in ((m0, k_ul), (m1, k_ur), (m2, k_lr), (m3, k_ll)):
                if not mask_c.any():
                    continue
                pos = np.flatnonzero(mask_c)
                vals = corner_vals[pos]
                code_c = (
                    ((k_ul[pos] == vals).astype(np.uint8) << 3)
                    | ((k_ur[pos] == vals).astype(np.uint8) << 2)
                    | ((k_lr[pos] == vals).astype(np.uint8) << 1)
                    | (k_ll[pos] == vals).astype(np.uint8)
                )
                parts_lbl.append(vals)
                parts_pos.append(pos)
                parts_code.append(code_c)

            if parts_lbl:
                all_lbl = np.concatenate(parts_lbl)
                all_pos = np.concatenate(parts_pos)
                all_code = np.concatenate(parts_code)
                pos_bits = max(1, len(kr2).bit_length())
                sort_key = (all_lbl.astype(np.int64) << pos_bits) | all_pos.astype(np.int64)
                order = np.argsort(sort_key)
                s_lbl = all_lbl[order]
                s_pos = all_pos[order]
                s_code = all_code[order]
                uniq_lbl, starts, counts = np.unique(s_lbl, return_index=True, return_counts=True)
                for lbl_i, st_i, cnt_i in zip(
                    uniq_lbl.tolist(), starts.tolist(), counts.tolist(), strict=True
                ):
                    sl = slice(st_i, st_i + cnt_i)
                    cell_idx = s_pos[sl]
                    u_arr, v_arr = _emit_segments(s_code[sl], kr2[cell_idx], kc2[cell_idx], stride)
                    ring_cache[leaf_groups[lbl_i]] = _trace_cycles(
                        u_arr, v_arr, stride, max_node, (0, 0), to_display
                    )

        regions: list[list[object]] = []
        for idx_l, sid_np in enumerate(ids):
            sid = int(sid_np)
            if sid == 0:
                continue
            rings = ring_cache.get(leaf_groups[idx_l], [])
            if rings:
                regions.append([sid, rings])
                traced.drawn.add(sid)
        traced.levels.append(regions)

    traced.left = mask_rings(grid.left & (grid.labels > 0), (0, 0), to_display)
    return traced
