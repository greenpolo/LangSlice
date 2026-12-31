"""A section's atlas regions as outlines: polygons on its image file for the QuPath and Fiji
exports, and border rings in display pixels for the run viewer.

Both trace each region's mask with OpenCV's ``findContours``, a region's mask holding the pixels
of its own id and of every subregion's.

The QuPath and Fiji regions are traced on the section's maps on its working-copy grid (the
deformation included), simplified, and scaled to the image file's full-resolution pixels (x
right, y down from the top left corner of the image, a pixel spanning one unit), which QuPath and
ImageJ both use. Every region on the section is traced with every region above it, nested as the
atlas ontology nests them: per hemisphere (the animal's, from each pixel's atlas point) for the
Fiji export, or once over both hemispheres with each hemisphere's outline beside them for the
QuPath export, as ABBA writes them.

The run viewer's labels come from the same placement on a grid of the image file about a third
of an atlas voxel a pixel. Each grid point takes the region with the most weight among the 4 x 4
atlas voxels around it, weighted by a narrow Gaussian of the distance, rather than the one
nearest voxel: the borders follow the atlas's regions without the staircase of its voxels, which
shows as soon as a slide is zoomed past the atlas's resolution, and the regions still tile the
section. Each region's line runs through the midpoints between its inside and outside pixels
(its pixels four-connected, the outside eight-connected, as marching squares at iso 0.5 draws
it), so two neighbouring regions trace the very same line: ``findContours`` follows it on the
mask at doubled resolution (:func:`_doubled`). Only exactly collinear points are dropped.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy import ndimage

from langslice.core.atlas.detail import RING_UNIT_PX, SIDE_NAMES, DetailLevel, at_depth
from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.atlas.planes import left_of_voxels
from langslice.core.atlas.regions import HEMISPHERES, LEFT, Hemisphere
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.maps.section_maps import GridSampler, section_frame, section_labels
from langslice.core.sections.reading import working_size
from langslice.job.exports.placed import sections_cost
from langslice.runtime import executor

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.job.exports.placed import Placed

Ring = np.ndarray
Polygon = list[Ring]
Box = tuple[slice, slice]


@dataclass(frozen=True)
class RoiTracing:
    """How the QuPath and Fiji regions are traced: rings simplified to ``tolerance_px`` working
    pixels, pieces smaller than ``min_area_px`` working pixels left out, coordinates rounded to
    ``decimals``."""

    tolerance_px: float = 0.75
    min_area_px: float = 4.0
    decimals: int = 2


ROI_TRACING = RoiTracing()


@dataclass(frozen=True)
class BorderTracing:
    """How the run viewer's rings are traced: the label grid holds ``grid_px_per_voxel``
    pixels per atlas voxel along each axis, never finer than the file and at most
    ``max_grid_px`` on its long edge; rings of fewer than ``min_points`` points or smaller than
    ``min_area_px`` grid pixels are left out. ``smooth_voxels`` is the Gaussian's width in atlas
    voxels that weighs the voxels around a grid point (small enough that a region one voxel
    wide keeps its voxels); ``chunk_points`` how many grid points are weighed at once, and
    ``block_rows`` how many rows of the label grid are placed at once."""

    grid_px_per_voxel: float = 3.0
    smooth_voxels: float = 0.7
    chunk_points: int = 8192
    block_rows: int = 256
    max_grid_px: int = 4096
    min_points: int = 3
    min_area_px: float = 2.0


BORDER_TRACING = BorderTracing()


@dataclass(frozen=True)
class _Leaves:
    """A label image's ids in ascending order (``ids``), each pixel's place among them
    (``index``) and the rows and columns each id spans (``boxes``)."""

    ids: np.ndarray
    index: np.ndarray
    boxes: list[Box]

    @classmethod
    def of(cls, labels: np.ndarray) -> _Leaves:
        flat = labels.ravel()
        ids = np.unique(flat[np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])])
        index = np.searchsorted(ids, labels).astype(np.int32)
        boxes = [box for box in ndimage.find_objects(index + 1) if box is not None]
        return cls(ids, index, boxes)

    def mask(self, members: Sequence[int]) -> tuple[Box, np.ndarray]:
        """The pixels of the ids at places *members*, over the box they span."""
        boxes = [self.boxes[member] for member in members]
        rows = slice(min(box[0].start for box in boxes), max(box[0].stop for box in boxes))
        cols = slice(min(box[1].start for box in boxes), max(box[1].stop for box in boxes))
        held = np.zeros(len(self.ids), dtype=bool)
        held[list(members)] = True
        return (rows, cols), held[self.index[rows, cols]]


@dataclass(frozen=True)
class RegionOutline:
    """One region on one hemisphere of a section, or on both (``side`` None).

    ``polygons`` are its pieces in file pixels, each an outer ring and then its holes, every
    ring an ``(n, 2)`` array of ``x, y`` closed (its last point its first); ``children`` its
    subregions on the section.
    """

    region_id: int
    parent_id: int
    acronym: str
    name: str
    side: Hemisphere | None
    colour: tuple[int, int, int]
    polygons: list[Polygon]
    children: list[RegionOutline] = field(default_factory=list)

    @property
    def label(self) -> str:
        """``<side>: <acronym>``, as QuPath shows the region's class."""
        return f"{SIDE_NAMES[self.side] if self.side else ''}: {self.acronym}"

    def walk(self) -> list[RegionOutline]:
        """This region, then each subregion's walk, in order."""
        found: list[RegionOutline] = [self]
        for child in self.children:
            found += child.walk()
        return found


@dataclass(frozen=True)
class SectionOutlines:
    """A section's regions: ``regions`` holds the top regions (of each hemisphere, or of both),
    ``hemispheres`` each hemisphere's outline by side when the regions hold both (every pixel of
    the file, the ones outside the atlas going with the nearest one inside), ``file_size`` is the
    image file's ``(width, height)``."""

    section_id: str
    file_size: tuple[int, int]
    regions: list[RegionOutline]
    hemispheres: dict[Hemisphere, list[Polygon]] = field(default_factory=dict)

    def walk(self) -> list[RegionOutline]:
        """Every region, each before its subregions."""
        found: list[RegionOutline] = []
        for region in self.regions:
            found += region.walk()
        return found


def rings(
    mask: np.ndarray, scale: tuple[float, float], origin: tuple[int, int] = (0, 0)
) -> list[Polygon]:
    """The polygons (outer ring, then its holes, each a closed ``(n, 2)`` array) of *mask*, a
    window of the working grid whose top left pixel is *origin* ``(x, y)``, in file pixels."""
    contours, hierarchy = cv2.findContours(
        mask.view(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []
    found: dict[int, Ring] = {}
    for index, contour in enumerate(contours):
        if cv2.contourArea(contour) < ROI_TRACING.min_area_px:
            continue
        simple = cv2.approxPolyDP(contour, ROI_TRACING.tolerance_px, True).reshape(-1, 2)
        if len(simple) < 3:
            continue
        closed = np.concatenate([simple, simple[:1]]).astype(np.float64)
        closed = (closed + np.asarray(origin) + 0.5) * np.asarray(scale)
        found[index] = np.round(closed, ROI_TRACING.decimals)
    links = hierarchy[0].tolist()
    polygons: list[Polygon] = []
    for index, outer in found.items():
        if links[index][3] != -1:
            continue
        holes: list[Ring] = []
        child = links[index][2]
        while child != -1:
            if child in found:
                holes.append(found[child])
            child = links[child][0]
        polygons.append([outer, *holes])
    return polygons


def _hemispheres(
    labels: np.ndarray, left: np.ndarray, scale: tuple[float, float]
) -> dict[Hemisphere, list[Polygon]]:
    """Each hemisphere's outline over the whole grid: a pixel inside the atlas on its own side,
    every other pixel on the side of the nearest pixel inside."""
    inside = labels > 0
    if not inside.any():
        return {}
    nearest = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    rows, cols = np.asarray(nearest)
    on_left = left[rows, cols]
    return {"left": rings(on_left, scale), "right": rings(~on_left, scale)}


def _region_outlines(
    ontology: Ontology, labels: np.ndarray, side: Hemisphere | None, scale: tuple[float, float]
) -> list[RegionOutline]:
    """The regions of *labels* (0 where the side's pixels are not) with every region above
    them, each traced over its own pixels and its subregions', the top regions first."""
    leaves = _Leaves.of(labels)
    members: dict[int, list[int]] = {}
    for place, sid in enumerate(leaves.ids.tolist()):
        if sid != 0 and sid in ontology:
            for region in (sid, *ontology.ancestors(sid)):
                members.setdefault(region, []).append(place)
    below: dict[int, list[int]] = {}
    for sid in sorted(members, key=lambda region: (ontology.depth[region], region)):
        below.setdefault(ontology.parent.get(sid, 0), []).append(sid)

    def outline(sid: int) -> RegionOutline | None:
        (rows, cols), mask = leaves.mask(members[sid])
        polygons = rings(mask, scale, (cols.start, rows.start))
        if not polygons:
            return None
        return RegionOutline(
            region_id=sid,
            parent_id=int(ontology.parent.get(sid, 0)),
            acronym=ontology.acronym[sid],
            name=ontology.name[sid],
            side=side,
            colour=ontology.colour[sid],
            polygons=polygons,
            children=[found for child in below.get(sid, []) if (found := outline(child))],
        )

    return [found for sid in below.get(0, []) if (found := outline(sid))]


def section_outlines(placed: Placed, record: SectionRecord, *, split: bool) -> SectionOutlines:
    """One placed section's regions traced on its working copy, in its file's pixels: each
    hemisphere's apart when *split*, else both at once with the hemispheres' outlines.

    ``ValueError`` when its applied record or image file cannot be read.
    """
    frame = section_frame(placed.state, placed.workspace, record)
    labelled = section_labels(placed.workspace, frame, placed.warp(record))
    labels, left = labelled.labels, labelled.left
    scale = (
        frame.file_size[0] / float(labelled.grid_size[0]),
        frame.file_size[1] / float(labelled.grid_size[1]),
    )
    ontology = ontology_of(placed.workspace.atlas)
    if not split:
        return SectionOutlines(
            section_id=record.id,
            file_size=frame.file_size,
            regions=_region_outlines(ontology, labels, None, scale),
            hemispheres=_hemispheres(labels, left, scale),
        )
    regions: list[RegionOutline] = []
    for side in HEMISPHERES:
        on_side = left if side == LEFT else ~left
        regions += _region_outlines(ontology, np.where(on_side, labels, 0), side, scale)
    return SectionOutlines(section_id=record.id, file_size=frame.file_size, regions=regions)


OUTLINE_BYTES_PER_WORKING_PX = 96


def outline_cost(stack: Placed, records: Sequence[SectionRecord]) -> executor.Cost:
    """The cores each section holds while it is traced, so as many run at once as fit in
    memory: tracing a section holds its maps, leaf places, masks and the nearest pixel inside
    the atlas of each pixel on its working grid, about :data:`OUTLINE_BYTES_PER_WORKING_PX` a
    pixel. Loads the atlas's ontology first, once, which every section reads."""
    ontology_of(stack.workspace.atlas)
    largest = 0
    for record in records:
        try:
            sized = working_size(stack.workspace.image_path(record.id))
        except IMAGE_FAILURES:
            continue
        if sized is not None:
            (width, height), _factor = sized
            largest = max(largest, width * height * OUTLINE_BYTES_PER_WORKING_PX)
    return sections_cost(largest)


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
    """The label grid's ``(width, height)`` for *frame*'s file (:class:`BorderTracing`)."""
    voxel_um = min(float(value) for value in frame.atlas["resolution_um"])
    target_um = voxel_um / BORDER_TRACING.grid_px_per_voxel
    scale = min(1.0, frame.file_um_per_px / target_um)
    width = max(1, round(frame.file_size[0] * scale))
    height = max(1, round(frame.file_size[1] * scale))
    longest = max(width, height)
    if longest > BORDER_TRACING.max_grid_px:
        shrink = BORDER_TRACING.max_grid_px / float(longest)
        width, height = max(1, round(width * shrink)), max(1, round(height * shrink))
    return width, height


def _uniform(annotation: np.ndarray) -> np.ndarray:
    """Where the 4 x 4 window ``[row - 1..row + 2, col - 1..col + 2]`` of each ``(row, col)``
    lies inside *annotation* and holds a single id."""
    rows, cols = annotation.shape[:2]
    uniform = np.zeros((rows, cols), dtype=bool)
    if rows < 4 or cols < 4:
        return uniform
    windows = np.lib.stride_tricks.sliding_window_view(annotation, (4, 4))
    uniform[1 : rows - 2, 1 : cols - 2] = (windows == windows[:, :, :1, :1]).all(axis=(2, 3))
    return uniform


def _smooth_points(annotation: np.ndarray, uniform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The Gaussian-weighted mode of the 4 x 4 atlas voxels around each of ``(n, 2)`` native
    points of *annotation* (``0`` off the plane); on a tie, the id met first in the window."""
    rows, cols = annotation.shape[:2]
    base = np.floor(points).astype(np.int64)
    base_col, base_row = base[:, 0], base[:, 1]
    out = np.zeros(len(points), dtype=np.uint32)
    on_plane = (base_row >= 0) & (base_row < rows) & (base_col >= 0) & (base_col < cols)
    same = np.zeros(len(points), dtype=bool)
    same[on_plane] = uniform[base_row[on_plane], base_col[on_plane]]
    out[same] = annotation[base_row[same], base_col[same]]
    todo = np.flatnonzero(~same)
    steps = np.arange(-1, 3)
    spread = -1.0 / (2.0 * BORDER_TRACING.smooth_voxels**2)
    for start in range(0, len(todo), BORDER_TRACING.chunk_points):
        chunk = todo[start : start + BORDER_TRACING.chunk_points]
        col = base_col[chunk, None] + steps
        row = base_row[chunk, None] + steps
        off_x = steps - (points[chunk, 0] - base_col[chunk])[:, None]
        off_y = steps - (points[chunk, 1] - base_row[chunk])[:, None]
        weight = np.exp(off_y**2 * spread)[:, :, None] * np.exp(off_x**2 * spread)[:, None, :]
        inside = ((row >= 0) & (row < rows))[:, :, None] & ((col >= 0) & (col < cols))[:, None, :]
        gathered = annotation[
            np.clip(row, 0, rows - 1)[:, :, None], np.clip(col, 0, cols - 1)[:, None, :]
        ]
        ids = np.where(inside, gathered, 0).reshape(-1, 16)
        score = np.einsum("nij,nj->ni", ids[:, :, None] == ids[:, None, :], weight.reshape(-1, 16))
        out[chunk] = ids[np.arange(len(ids)), np.argmax(score, axis=1)]
    return out


def label_grid(atlas: object, frame: SectionFrame, warp: DeformableRecord | None) -> LabelGrid:
    """The section's labels and left hemisphere on its :func:`grid_size` grid, placed by its
    frame and through *warp* when given, as :func:`~langslice.core.maps.section_maps.section_maps`
    places them."""
    width, height = grid_size(frame)
    sampler = GridSampler(frame, warp, (width, height))
    resolution = np.asarray(frame.atlas["resolution_um"], dtype=np.float64)
    annotation = frame.plane.array
    uniform = _uniform(annotation)
    labels = np.zeros((height, width), dtype=np.uint32)
    left = np.zeros((height, width), dtype=bool)
    for r0 in range(0, height, BORDER_TRACING.block_rows):
        r1 = min(height, r0 + BORDER_TRACING.block_rows)
        native = sampler.native(r0, r1, 0, width)
        um, ids = frame.place(native)
        inside = ids > 0
        if inside.any():
            ids[inside] = _smooth_points(annotation, uniform, native[inside])
            labels[r0:r1] = ids
            inside = ids > 0
            if inside.any():
                rows = left[r0:r1]
                rows[inside] = left_of_voxels(atlas, (um[inside] / resolution).T)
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
    empty list when it is under :data:`BORDER_TRACING`'s ``min_points`` or ``min_area_px``."""
    before, after = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
    turn = (points - before)[:, ::-1] * (after - points)
    points = points[turn[:, 0] != turn[:, 1]]
    if len(points) < BORDER_TRACING.min_points:
        return []
    pc, pr = points[:, 0], points[:, 1]
    area8 = abs(int(np.dot(pr, np.roll(pc, -1)) - np.dot(pc, np.roll(pr, -1))))
    if area8 < BORDER_TRACING.min_area_px * 8.0:
        return []
    grid = np.c_[pc * 0.5 + (offset[1] - 1.0), pr * 0.5 + (offset[0] - 1.0), np.ones(len(pc))]
    steps = np.round((grid @ to_display.T)[:, :2] / RING_UNIT_PX).astype(np.int64)
    steps[1:] = np.diff(steps, axis=0)
    return steps.ravel().tolist()


def mask_rings(
    mask: np.ndarray, offset: tuple[int, int], to_display: np.ndarray
) -> list[list[int]]:
    """The rings of *mask* (a crop of the grid whose top-left pixel is grid ``offset`` ``(row,
    col)``), in display coordinates (*to_display*, 3x3 from a grid pixel centre ``[col, row,
    1]``), each a flat ``[x0, y0, x1 - x0, y1 - y0, ...]`` list in :data:`RING_UNIT_PX` pixels
    (:func:`ring_points` reads one back)."""
    contours, hierarchy = cv2.findContours(_doubled(mask), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    found: list[list[int]] = []
    for contour, link in zip(contours, hierarchy[0].tolist(), strict=True):
        if link[3] == -1:
            continue
        ring = _stored(contour.reshape(-1, 2).astype(np.int64) - 1, offset, to_display)
        if ring:
            found.append(ring)
    return found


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
    leaves = _Leaves.of(grid.labels)
    cached: dict[tuple[int, ...], list[list[int]]] = {}
    traced = Traced()
    for level in levels:
        drawn = [at_depth(ontology, int(sid), level.depth) for sid in leaves.ids]
        members: dict[int, list[int]] = {}
        for place, sid in enumerate(drawn):
            if sid != 0:
                members.setdefault(sid, []).append(place)
        regions: list[list[object]] = []
        for sid, held in sorted(members.items()):
            key = tuple(held)
            if key not in cached:
                (rows, cols), mask = leaves.mask(held)
                cached[key] = mask_rings(mask, (rows.start, cols.start), to_display)
            if cached[key]:
                regions.append([sid, cached[key]])
                traced.drawn.add(sid)
        traced.levels.append(regions)
    traced.left = mask_rings(grid.left & (grid.labels > 0), (0, 0), to_display)
    return traced
