"""A section's atlas regions as outlines: polygons in its file's pixels for QuPath and Fiji,
and border rings in display pixels for the run viewer, each region's mask (its own pixels and
its subregions') traced with OpenCV's ``findContours``; and the Fiji export, one ImageJ ROI set
per section, ``exports/fiji/<name>.zip``, for Fiji's ROI Manager."""

from __future__ import annotations

import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
from roifile import ROI_OPTIONS, ROI_TYPE, ImagejRoi
from scipy import ndimage

from langslice.core.atlas.detail import RING_UNIT_PX, SIDE_NAMES, DetailLevel, at_depth
from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.atlas.planes import left_of_voxels
from langslice.core.atlas.regions import HEMISPHERES, LEFT, Hemisphere
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.maps.section_maps import section_frame
from langslice.core.sections.reading import working_size
from langslice.job.converting import full_copy
from langslice.job.exports.maps import GridSampler, section_labels
from langslice.job.exports.placed import (
    FijiFacts,
    Placed,
    Written,
    each_section,
    placed_records,
    sections_cost,
)
from langslice.runtime import executor
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord

Ring = np.ndarray
Polygon = list[Ring]
Box = tuple[slice, slice]
OUTLINE_BYTES_PER_WORKING_PX = 96


@dataclass(frozen=True)
class RoiTracing:
    """The QuPath and Fiji regions, traced on the section's working copy: rings simplified to
    ``tolerance_px``, pieces under ``min_area_px`` left out, coordinates to ``decimals``."""

    tolerance_px: float = 0.75
    min_area_px: float = 4.0
    decimals: int = 2


ROI_TRACING = RoiTracing()


@dataclass(frozen=True)
class BorderTracing:
    """The run viewer's rings: a label grid of ``grid_px_per_voxel`` pixels per atlas voxel
    (no finer than the file, at most ``max_grid_px`` long), each pixel the region weighing most
    among the 4 x 4 voxels around it under a Gaussian ``smooth_voxels`` wide; ``chunk_points``
    weighed and ``block_rows`` placed at once; rings under ``min_points`` or ``min_area_px``
    left out."""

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
    """A label image's sorted ``ids``, each pixel's place among them and each id's box."""

    ids: np.ndarray
    index: np.ndarray
    boxes: list[Box]

    @classmethod
    def of(cls, labels: np.ndarray) -> _Leaves:
        flat = labels.ravel()
        ids = np.unique(flat[np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])])
        index = np.searchsorted(ids, labels).astype(np.int32)
        found = cast("list[Box | None]", ndimage.find_objects(index + 1))
        return cls(ids, index, [box for box in found if box is not None])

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
    """One region on one hemisphere of a section, or on both (``side`` None): its pieces in
    file pixels, each an outer ring then its holes (closed ``(n, 2)`` ``x, y``)."""

    region_id: int
    parent_id: int
    acronym: str
    name: str
    side: Hemisphere | None
    colour: tuple[int, int, int]
    polygons: list[Polygon]


@dataclass(frozen=True)
class SectionOutlines:
    """A section's regions, each before its subregions, and with both hemispheres at once
    each hemisphere's outline over the whole file."""

    regions: list[RegionOutline]
    hemispheres: dict[Hemisphere, list[Polygon]] = field(default_factory=dict)


def rings(
    mask: np.ndarray, scale: tuple[float, float], origin: tuple[int, int] = (0, 0)
) -> list[Polygon]:
    """The polygons of *mask*, a window of the working grid from *origin* ``(x, y)``, in file
    pixels."""
    contours, hierarchy = cv2.findContours(
        mask.view(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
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
    links = cast("list[list[int]]", hierarchy[0].tolist())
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


def _region_outlines(
    ontology: Ontology, labels: np.ndarray, side: Hemisphere | None, scale: tuple[float, float]
) -> list[RegionOutline]:
    """The regions of *labels* with every region above them, each before its subregions; a
    region with no outline leaves out its subregions."""
    leaves = _Leaves.of(labels)
    members: dict[int, list[int]] = {}
    for place, sid in enumerate(leaves.ids.tolist()):
        if sid != 0 and sid in ontology:
            for region in (sid, *ontology.ancestors(sid)):
                members.setdefault(region, []).append(place)
    below: dict[int, list[int]] = {}
    for sid in sorted(members, key=lambda region: (ontology.depth[region], region)):
        below.setdefault(ontology.parent.get(sid, 0), []).append(sid)
    found: list[RegionOutline] = []

    def outline(sid: int) -> None:
        (rows, cols), mask = leaves.mask(members[sid])
        polygons = rings(mask, scale, (cols.start, rows.start))
        if polygons:
            parent = int(ontology.parent.get(sid, 0))
            acronym, name, colour = ontology.acronym[sid], ontology.name[sid], ontology.colour[sid]
            found.append(RegionOutline(sid, parent, acronym, name, side, colour, polygons))
            for child in below.get(sid, []):
                outline(child)

    for sid in below.get(0, []):
        outline(sid)
    return found


def section_outlines(placed: Placed, record: SectionRecord, *, split: bool) -> SectionOutlines:
    """One placed section's regions in its file's pixels: each hemisphere's apart when *split*,
    else both at once with the hemispheres' outlines; ``ValueError`` when it cannot be read."""
    frame = section_frame(placed.state, placed.workspace, record)
    labelled = section_labels(placed.workspace, frame, placed.warp(record))
    labels, left = labelled.labels, labelled.left
    scale = (
        frame.file_size[0] / float(labelled.grid_size[0]),
        frame.file_size[1] / float(labelled.grid_size[1]),
    )
    ontology = ontology_of(placed.workspace.atlas)
    if split:
        regions: list[RegionOutline] = []
        for side in HEMISPHERES:
            on_side = left if side == LEFT else ~left
            regions += _region_outlines(ontology, np.where(on_side, labels, 0), side, scale)
        return SectionOutlines(regions)
    hemispheres: dict[Hemisphere, list[Polygon]] = {}
    inside = labels > 0
    if inside.any():
        nearest = ndimage.distance_transform_edt(
            ~inside, return_distances=False, return_indices=True
        )
        rows, cols = cast("np.ndarray", nearest)
        on_left = left[rows, cols]
        hemispheres = {"left": rings(on_left, scale), "right": rings(~on_left, scale)}
    return SectionOutlines(_region_outlines(ontology, labels, None, scale), hemispheres)


def outline_cost(stack: Placed, records: Sequence[SectionRecord]) -> executor.Cost:
    """The cores each section holds while it is traced (about
    :data:`OUTLINE_BYTES_PER_WORKING_PX` a working pixel); loads the ontology once first."""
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
    """A section's atlas ids (0 outside the atlas) and left hemisphere on a grid of its file."""

    labels: np.ndarray
    left: np.ndarray
    size: tuple[int, int]

    def to_file(self, file_size: tuple[int, int]) -> np.ndarray:
        """3x3: a grid pixel centre ``[col, row, 1]`` to continuous file coordinates."""
        sx = file_size[0] / float(self.size[0])
        sy = file_size[1] / float(self.size[1])
        return np.array([[sx, 0.0, 0.5 * sx], [0.0, sy, 0.5 * sy], [0.0, 0.0, 1.0]])


def grid_size(frame: SectionFrame) -> tuple[int, int]:
    """The label grid's ``(width, height)`` for *frame*'s file (:class:`BorderTracing`)."""
    voxel_um = min(float(value) for value in frame.atlas.resolution_um)
    scale = min(1.0, frame.file_um_per_px / (voxel_um / BORDER_TRACING.grid_px_per_voxel))
    width = max(1, round(frame.file_size[0] * scale))
    height = max(1, round(frame.file_size[1] * scale))
    longest = max(width, height)
    if longest > BORDER_TRACING.max_grid_px:
        shrink = BORDER_TRACING.max_grid_px / float(longest)
        width, height = max(1, round(width * shrink)), max(1, round(height * shrink))
    return width, height


def _smooth_points(annotation: np.ndarray, uniform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The Gaussian-weighted mode of the 4 x 4 voxels around each native point (0 off the
    plane; a tie goes to the id met first); *uniform* marks the voxels whose window is one id."""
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


def label_grid(atlas: BrainAtlas, frame: SectionFrame, warp: DeformableRecord | None) -> LabelGrid:
    """The section's labels and left hemisphere on its :func:`grid_size` grid, through *warp*
    when given."""
    width, height = grid_size(frame)
    sampler = GridSampler(frame, warp, (width, height))
    resolution = np.asarray(frame.atlas.resolution_um, dtype=np.float64)
    annotation = frame.plane.array
    uniform = np.zeros(annotation.shape[:2], dtype=bool)
    if min(annotation.shape[:2]) >= 4:
        windows = np.lib.stride_tricks.sliding_window_view(annotation, (4, 4))
        uniform[1:-2, 1:-2] = (windows == windows[:, :, :1, :1]).all(axis=(2, 3))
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


def mask_rings(
    mask: np.ndarray, offset: tuple[int, int], to_display: np.ndarray
) -> list[list[int]]:
    """The rings of *mask* (a crop of the grid from ``offset`` ``(row, col)``) in display
    coordinates (*to_display*, 3x3 from ``[col, row, 1]``), each ``[x0, y0, dx1, dy1, ...]`` in
    :data:`RING_UNIT_PX` pixels: lines through the midpoints between inside and outside pixels
    (inside four-connected), so two neighbouring regions trace the same line."""
    padded = np.pad(mask.astype(bool), 1)
    height, width = padded.shape
    doubled = np.zeros((2 * height + 1, 2 * width + 1), dtype=np.uint8)
    places = doubled[1:-1, 1:-1]
    places[0::2, 0::2] = ~padded
    places[0::2, 1::2] = ~(padded[:, :-1] & padded[:, 1:])
    places[1::2, 0::2] = ~(padded[:-1] & padded[1:])
    inside = padded[:-1, :-1].astype(np.uint8) + padded[:-1, 1:] + padded[1:, :-1] + padded[1:, 1:]
    places[1::2, 1::2] = inside <= 2
    contours, hierarchy = cv2.findContours(doubled, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if len(contours) == 0:
        return []
    found: list[list[int]] = []
    for contour, link in zip(contours, cast("list[list[int]]", hierarchy[0].tolist()), strict=True):
        if link[3] == -1:
            continue
        points = contour.reshape(-1, 2).astype(np.int64) - 1
        before, after = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
        turn = (points - before)[:, ::-1] * (after - points)
        points = points[turn[:, 0] != turn[:, 1]]
        if len(points) < BORDER_TRACING.min_points:
            continue
        pc, pr = points[:, 0], points[:, 1]
        area8 = abs(int(np.dot(pr, np.roll(pc, -1)) - np.dot(pc, np.roll(pr, -1))))
        if area8 < BORDER_TRACING.min_area_px * 8.0:
            continue
        grid = np.c_[pc * 0.5 + (offset[1] - 1.0), pr * 0.5 + (offset[0] - 1.0), np.ones(len(pc))]
        steps = np.round((grid @ to_display.T)[:, :2] / RING_UNIT_PX).astype(np.int64)
        steps[1:] = np.diff(steps, axis=0)
        found.append(cast("list[int]", steps.ravel().tolist()))
    return found


@dataclass
class Traced:
    """One layer of a section: per detail level ``[[id, [ring, ...]], ...]``, the left
    hemisphere's rings and every id drawn."""

    levels: list[list[list[object]]] = field(default_factory=list[list[list[object]]])
    left: list[list[int]] = field(default_factory=list[list[int]])
    drawn: set[int] = field(default_factory=set[int])


def trace(
    ontology: Ontology, grid: LabelGrid, levels: Iterable[DetailLevel], to_display: np.ndarray
) -> Traced:
    """Every detail level's region rings of *grid* and its left hemisphere's, in display
    coordinates; a region is traced once for all levels that draw the same pixels."""
    leaves = _Leaves.of(grid.labels)
    cached: dict[tuple[int, ...], list[list[int]]] = {}
    traced = Traced()
    for level in levels:
        members: dict[int, list[int]] = {}
        for place, sid in enumerate(leaves.ids):
            drawn = at_depth(ontology, int(sid), level.depth)
            if drawn != 0:
                members.setdefault(drawn, []).append(place)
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


PATH_MOVE, PATH_LINE, PATH_CLOSE = 0.0, 1.0, 4.0


def outline_roi(polygons: list[Polygon], name: str, colour: tuple[int, int, int]) -> ImagejRoi:
    """*polygons* (file pixels) as one ImageJ ROI named *name*, outlined in *colour*: a polygon
    ROI for one piece without holes, else a composite ROI of its pieces and holes."""
    if len(polygons) == 1 and len(polygons[0]) == 1:
        roi = ImagejRoi.frompoints(polygons[0][0][:-1], name=name)
        roi.roitype = ROI_TYPE.POLYGON
        roi.options = ROI_OPTIONS.SUB_PIXEL_RESOLUTION
    else:
        roi = ImagejRoi(name=name)
        roi.roitype = ROI_TYPE.RECT
        steps: list[np.ndarray] = []
        for ring in (ring for polygon in polygons for ring in polygon):
            moves = np.full(len(ring) - 1, PATH_LINE)
            moves[0] = PATH_MOVE
            steps += [np.column_stack([moves, ring[:-1]]).ravel(), np.array([PATH_CLOSE])]
        roi.multi_coordinates = np.concatenate(steps).astype(np.float32)
        roi.shape_roi_size = len(roi.multi_coordinates)
        points = np.concatenate([ring for polygon in polygons for ring in polygon])
        low, high = np.floor(points.min(axis=0)), np.ceil(points.max(axis=0))
        roi.left, roi.top = int(low[0]), int(low[1])
        roi.right, roi.bottom = int(high[0]), int(high[1])
    roi.stroke_color = bytes((255, *colour))
    return roi


def write_roi_set(path: Path, rois: list[ImagejRoi]) -> int:
    """Write *rois* as one ROI set of ``<name>.roi`` entries (ImageJ reads an acronym's ``/``
    whole); how many it holds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        atomic_file(path, "wb") as handle,
        zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as archive,
    ):
        for roi in rois:
            archive.writestr(f"{roi.name}.roi", roi.tobytes())
    return len(rois)


def write_fiji(stack: Placed, sections: Sequence[str]) -> Written:
    """Write the ROI sets of the placed sections among *sections* (every one when empty), each
    region of each hemisphere one ROI with its properties; refused when none is placed."""
    records, skipped = placed_records(stack, sections)
    folder = stack.out / "fiji"

    def write_set(record: SectionRecord) -> tuple[Path, int, Path]:
        image = full_copy(stack.workspace.image_path(record.id))
        rois: list[ImagejRoi] = []
        for region in section_outlines(stack, record, split=True).regions:
            side = SIDE_NAMES[region.side] if region.side else ""
            roi = outline_roi(region.polygons, f"{side}: {region.acronym}", region.colour)
            properties = (
                ("id", region.region_id),
                ("parent_id", region.parent_id),
                ("acronym", region.acronym),
                ("name", region.name),
                ("hemisphere", side or None),
            )
            roi.props = "".join(f"{key}: {value}\n" for key, value in properties)
            rois.append(roi)
        path = folder / f"{stack.job.layout.section_name(record.id)}.zip"
        return path, write_roi_set(path, rois), image

    done, failed = each_section(stack, records, write_set, outline_cost(stack, records))
    regions = sum(count for _record, (_path, count, _image) in done)
    return Written(
        path=folder,
        message=f"{len(done)} sections, {regions} regions",
        files=[path for _record, (path, _count, _image) in done],
        sections=[record.id for record, _outcome in done],
        skipped=[*skipped, *failed],
        facts=FijiFacts(images={path: image for _record, (path, _count, image) in done}),
    )
