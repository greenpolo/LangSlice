"""A section's atlas regions as outlines on its image file: what the QuPath and Fiji exports
write.

The regions are traced on the section's maps on its working-copy grid (the deformation
included), simplified, and scaled to the image file's full-resolution pixels (x right, y down
from the top left corner of the image, a pixel spanning one unit), which QuPath and ImageJ
both use. Every region on the section is traced with every region above it, per hemisphere
(the animal's, from each pixel's atlas point), and holds its subregions as the atlas ontology
nests them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Generic, TypeVar

import cv2
import numpy as np
from scipy import ndimage

from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.maps.section_maps import SectionMaps, section_frame, section_maps
from langslice.core.pictures.layers import atlas_facts
from langslice.runtime import executor

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.workspace import Workspace
    from langslice.job.exports.exporter import Placed

SIDES = ("Left", "Right")
_T = TypeVar("_T")
Ring = np.ndarray
Polygon = list[Ring]


@dataclass(frozen=True)
class Outlines:
    """How regions are traced: rings simplified to ``tolerance_px`` working pixels, and
    pieces smaller than ``min_area_px`` working pixels left out. Coordinates are rounded to two
    decimals by vector arithmetic, but a value whose hundredths lie within ``tie_band`` of a
    halfway point is rounded as Python's exact ``round`` does, since vector arithmetic may fall
    on the other side of the halfway point there."""

    tolerance_px: float = 0.75
    min_area_px: float = 4.0
    tie_band: float = 1e-6


OUTLINES = Outlines()


@dataclass(frozen=True)
class RegionOutline:
    """One region on one hemisphere of a section.

    ``polygons`` are its pieces in file pixels, each an outer ring and then its holes, every
    ring an ``(n, 2)`` array of ``x, y`` closed (its last point its first); ``children`` its
    subregions on the section.
    """

    region_id: int
    parent_id: int
    acronym: str
    name: str
    side: str
    colour: tuple[int, int, int]
    polygons: list[Polygon]
    children: list[RegionOutline] = field(default_factory=list)

    @property
    def label(self) -> str:
        """``<side>: <acronym>``, as QuPath shows the region's class."""
        return f"{self.side}: {self.acronym}"

    def walk(self) -> list[RegionOutline]:
        """This region, then each subregion's walk, in order."""
        found: list[RegionOutline] = [self]
        for child in self.children:
            found += child.walk()
        return found


@dataclass(frozen=True)
class SectionOutlines:
    """A section's regions: ``inside`` outlines every pixel inside the atlas, ``regions`` holds
    each hemisphere's top regions, ``file_size`` is the image file's ``(width, height)``."""

    section_id: str
    file_size: tuple[int, int]
    inside: list[Polygon]
    regions: list[RegionOutline]

    def walk(self) -> list[RegionOutline]:
        """Every region, each before its subregions."""
        found: list[RegionOutline] = []
        for region in self.regions:
            found += region.walk()
        return found


def rounded(values: np.ndarray) -> np.ndarray:
    """*values* to two decimals, each as ``round(value, 2)`` gives it: the vector way, except
    the values within ``TIE_BAND`` of a halfway point, which Python's exact rounding settles."""
    scaled = values * 100.0
    result = np.rint(scaled) / 100.0
    near_tie = np.abs(scaled - np.floor(scaled) - 0.5) < OUTLINES.tie_band
    for index in np.flatnonzero(near_tie):
        result[index] = round(float(values[index]), 2)
    return result


def rings(
    mask: np.ndarray, scale: tuple[float, float], origin: tuple[int, int] = (0, 0)
) -> list[Polygon]:
    """The polygons (outer ring, then its holes) of *mask*, a window of the working grid whose
    top left pixel is *origin* ``(x, y)``, in file pixels."""
    contours, hierarchy = cv2.findContours(
        mask.view(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []
    simples: dict[int, np.ndarray] = {}
    for index, contour in enumerate(contours):
        if cv2.contourArea(contour) < OUTLINES.min_area_px:
            continue
        simple = cv2.approxPolyDP(contour, OUTLINES.tolerance_px, True).reshape(-1, 2)
        if len(simple) >= 3:
            simples[index] = simple
    if not simples:
        return []
    closed = np.concatenate(
        [part for simple in simples.values() for part in (simple, simple[:1])]
    ).astype(np.float64)
    closed[:, 0] = (closed[:, 0] + origin[0] + 0.5) * scale[0]
    closed[:, 1] = (closed[:, 1] + origin[1] + 0.5) * scale[1]
    points = rounded(closed.ravel()).reshape(-1, 2)
    ends = np.cumsum([len(simple) + 1 for simple in simples.values()]).tolist()
    found = {
        index: points[end - len(simple) - 1 : end]
        for (index, simple), end in zip(simples.items(), ends, strict=True)
    }
    polygons: list[Polygon] = []
    links = hierarchy[0].tolist()
    for index, link in enumerate(links):
        if link[3] != -1 or index not in found:
            continue
        holes: list[Ring] = []
        child = link[2]
        while child != -1:
            if child in found:
                holes.append(found[child])
            child = links[child][0]
        polygons.append([found[index], *holes])
    return polygons


def left_of(workspace: Workspace, maps: SectionMaps) -> np.ndarray:
    """Which pixels of *maps*' grid lie in the animal's left hemisphere."""
    atlas = workspace.atlas
    resolution = np.asarray(atlas_facts(atlas)["resolution_um"], dtype=np.float64)
    inside = maps.labels > 0
    left = np.zeros(maps.labels.shape, dtype=bool)
    if inside.any():
        voxels = (maps.coords[inside].astype(np.float64) / resolution).T
        left[inside] = AtlasPlanes.at(atlas, "coronal", 0.0).left_of_voxels(voxels)
    return left


def section_outlines(placed: Placed, record: SectionRecord) -> SectionOutlines:
    """One placed section's regions traced on its working copy, in its file's pixels.

    ``ValueError`` when its applied record or image file cannot be read.
    """
    frame = section_frame(placed.state, placed.workspace, record)
    warp, _stored = placed.warp(record)
    maps = section_maps(placed.workspace, frame, warp)
    scale = (
        frame.file_size[0] / float(maps.grid_size[0]),
        frame.file_size[1] / float(maps.grid_size[1]),
    )
    ontology = ontology_of(placed.workspace.atlas)
    grid = _KeyedGrid.of(maps.labels, left_of(placed.workspace, maps))
    regions: list[RegionOutline] = []
    for side in SIDES:
        on_side = [int(sid) for sid in grid.ids_on(side) if int(sid) in ontology]
        if not on_side:
            continue
        trace = _Tracer(ontology, grid, side, scale)
        regions += trace.under(0, _tree(ontology, on_side))
    return SectionOutlines(
        section_id=record.id,
        file_size=frame.file_size,
        inside=rings(maps.labels > 0, scale),
        regions=regions,
    )


@dataclass(frozen=True)
class Outlined(Generic[_T]):
    """One section of an export that writes outlines: *value* is what its writer made of them,
    None with *reason* when its record or image file could not be read."""

    value: _T | None = None
    reason: str = ""


def outline_sections(
    placed: Placed,
    records: list[SectionRecord],
    write: Callable[[SectionRecord, SectionOutlines], _T],
) -> list[Outlined[_T]]:
    """Trace each of *records* and hand its outlines to *write*, the sections side by side on
    the machine's cores; the outcomes in the order of *records*.

    ``placed.progress`` hears ``(0, total)`` first and ``(done, total)`` as each section is
    written, whichever finishes first. An error of *write* is raised once every section is done.
    """
    total = len(records)
    lock = threading.Lock()
    finished = 0
    placed.progress(0, total)
    ontology_of(placed.workspace.atlas)

    def work(record: SectionRecord) -> Outlined[_T]:
        nonlocal finished
        try:
            outlines = section_outlines(placed, record)
        except (OSError, ValueError) as exc:
            outcome: Outlined[_T] = Outlined(None, str(exc))
        else:
            outcome = Outlined(write(record, outlines))
        with lock:
            finished += 1
            placed.progress(finished, total)
        return outcome

    return executor.map(work, records)


def _tree(ontology: Ontology, present: list[int]) -> dict[int, list[int]]:
    """The regions *present* with every ancestor, as children by parent (0 for the top)."""
    held = set(present)
    for sid in present:
        held.update(ontology.ancestors(sid))
    below: dict[int, list[int]] = {}
    for sid in sorted(held, key=lambda region: (ontology.depth[region], region)):
        below.setdefault(ontology.parent.get(sid, 0), []).append(sid)
    return below


@dataclass(frozen=True)
class _KeyedGrid:
    """A section's label map with each pixel's region and hemisphere in one number.

    *ids* are the atlas ids on the grid in ascending order; a pixel's key is ``1 + 2 * index +
    left`` (*index* its id's place in *ids*, *left* its hemisphere), so one lookup table says
    which pixels a region and its subregions hold on one side. *boxes* are the rows and columns
    each key spans (:func:`scipy.ndimage.find_objects`) as ``(row start, row stop, column
    start, column stop)`` by ``key - 1``, with ``stop <= start`` for a key no pixel holds.
    """

    ids: np.ndarray
    keys: np.ndarray
    boxes: np.ndarray

    @classmethod
    def of(cls, labels: np.ndarray, left: np.ndarray) -> _KeyedGrid:
        """The grid of *labels* with the pixels in *left* on the left."""
        flat = labels.ravel()
        starts = np.empty(flat.shape, dtype=bool)
        starts[0] = True
        np.not_equal(flat[1:], flat[:-1], out=starts[1:])
        ids = np.unique(flat[starts])
        keys = np.searchsorted(ids, flat).astype(np.min_scalar_type(2 * len(ids) + 1))
        keys *= 2
        keys += left.ravel()
        keys += 1
        keys = keys.reshape(labels.shape)
        found = ndimage.find_objects(keys, max_label=2 * len(ids))
        boxes = np.zeros((len(found), 4), dtype=np.intp)
        for index, box in enumerate(found):
            if box is not None:
                boxes[index] = (box[0].start, box[0].stop, box[1].start, box[1].stop)
        return cls(ids, keys, boxes)

    @cached_property
    def place(self) -> dict[int, int]:
        """Each id's place in :attr:`ids`."""
        return {int(sid): index for index, sid in enumerate(self.ids)}

    @staticmethod
    def left_bit(side: str) -> int:
        """The part of a key that says *side*: 1 for the left, 0 for the right."""
        return 1 if side == "Left" else 0

    def side_boxes(self, side: str) -> np.ndarray:
        """The boxes of each id's pixels on *side*, by place in :attr:`ids`."""
        return self.boxes[self.left_bit(side) :: 2]

    def ids_on(self, side: str) -> np.ndarray:
        """The ids that have pixels on *side*, ascending."""
        boxes = self.side_boxes(side)
        return self.ids[boxes[:, 1] > boxes[:, 0]]


@dataclass
class _Tracer:
    """The regions of one hemisphere of *grid*: a region is traced in the window its pixels
    span on that side."""

    ontology: Ontology
    grid: _KeyedGrid
    side: str
    scale: tuple[float, float]

    def polygons(self, sid: int) -> list[Polygon]:
        """The outlines of region *sid* and its subregions on this side."""
        held = [
            self.grid.place[found]
            for found in (sid, *self.ontology.descendants(sid))
            if found in self.grid.place
        ]
        if not held:
            return []
        spans = self.grid.side_boxes(self.side)[held]
        row_start, column_start = int(spans[:, 0].min()), int(spans[:, 2].min())
        row_stop, column_stop = int(spans[:, 1].max()), int(spans[:, 3].max())
        if row_stop <= row_start:
            return []
        table = np.zeros(2 * len(self.grid.ids) + 1, dtype=bool)
        table[1 + 2 * np.asarray(held) + self.grid.left_bit(self.side)] = True
        window = self.grid.keys[row_start:row_stop, column_start:column_stop]
        return rings(table[window], self.scale, (column_start, row_start))

    def under(self, parent: int, tree: dict[int, list[int]]) -> list[RegionOutline]:
        """The outlines of *parent*'s children in *tree*, each holding its own."""
        found: list[RegionOutline] = []
        for sid in tree.get(parent, []):
            polygons = self.polygons(sid)
            if not polygons:
                continue
            found.append(
                RegionOutline(
                    region_id=sid,
                    parent_id=int(self.ontology.parent.get(sid, 0)),
                    acronym=self.ontology.acronym[sid],
                    name=self.ontology.name[sid],
                    side=self.side,
                    colour=self.ontology.colour[sid],
                    polygons=polygons,
                    children=self.under(sid, tree),
                )
            )
        return found
