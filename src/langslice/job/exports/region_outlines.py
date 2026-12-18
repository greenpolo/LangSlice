"""A section's atlas regions as outlines on its image file: what the QuPath and Fiji exports
write.

The regions are traced on the section's maps on its working-copy grid (the deformation
included), simplified, and scaled to the image file's full-resolution pixels (x right, y down
from the top left corner of the image, a pixel spanning one unit), which QuPath and ImageJ
both use. Every region on the section is traced with every region above it, and holds its
subregions as the atlas ontology nests them: per hemisphere (the animal's, from each pixel's
atlas point) for the Fiji export, or once over both hemispheres with each hemisphere's outline
beside them for the QuPath export, as ABBA writes them.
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
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.maps.section_maps import section_frame, section_labels
from langslice.core.sections.reading import working_size
from langslice.job.exports.exporter import sections_cost
from langslice.runtime import executor

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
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
    """One region on one hemisphere of a section (``side`` ``Left`` or ``Right``), or on both
    (``side`` empty).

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
    """A section's regions: ``regions`` holds the top regions (of each hemisphere, or of both),
    ``hemispheres`` each hemisphere's outline by side when the regions hold both (every pixel of
    the file, the ones outside the atlas going with the nearest one inside), ``file_size`` is the
    image file's ``(width, height)``."""

    section_id: str
    file_size: tuple[int, int]
    regions: list[RegionOutline]
    hemispheres: dict[str, list[Polygon]] = field(default_factory=dict)

    def walk(self) -> list[RegionOutline]:
        """Every region, each before its subregions."""
        found: list[RegionOutline] = []
        for region in self.regions:
            found += region.walk()
        return found


def rounded(values: np.ndarray) -> np.ndarray:
    """*values* to two decimals, each as ``round(value, 2)`` gives it: the vector way, except
    the values within :attr:`Outlines.tie_band` of a halfway point, which Python's exact
    rounding settles."""
    scaled = values * 100.0
    result = np.rint(scaled) / 100.0
    near_tie = np.abs(scaled - np.floor(scaled) - 0.5) < OUTLINES.tie_band
    for index in np.flatnonzero(near_tie):
        result[index] = round(float(values[index]), 2)
    return result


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


def _hemispheres(
    labels: np.ndarray, left: np.ndarray, scale: tuple[float, float]
) -> dict[str, list[Polygon]]:
    """Each hemisphere's outline over the whole grid: a pixel inside the atlas on its own side,
    every other pixel on the side of the nearest pixel inside."""
    inside = labels > 0
    if not inside.any():
        return {}
    nearest = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    rows, cols = np.asarray(nearest)
    on_left = left[rows, cols]
    return {"Left": rings(on_left, scale), "Right": rings(~on_left, scale)}


def section_outlines(placed: Placed, record: SectionRecord, *, split: bool) -> SectionOutlines:
    """One placed section's regions traced on its working copy, in its file's pixels: each
    hemisphere's apart when *split*, else both at once with the hemispheres' outlines.

    ``ValueError`` when its applied record or image file cannot be read.
    """
    frame = section_frame(placed.state, placed.workspace, record)
    warp, _stored = placed.warp(record)
    labelled = section_labels(placed.workspace, frame, warp)
    scale = (
        frame.file_size[0] / float(labelled.grid_size[0]),
        frame.file_size[1] / float(labelled.grid_size[1]),
    )
    ontology = ontology_of(placed.workspace.atlas)
    grid = _KeyedGrid.of(labelled.labels, labelled.left)
    regions: list[RegionOutline] = []
    for sides in [(side,) for side in SIDES] if split else [SIDES]:
        on_sides = sorted(
            {int(sid) for side in sides for sid in grid.ids_on(side) if int(sid) in ontology}
        )
        if not on_sides:
            continue
        trace = _Tracer(ontology, grid, sides, scale)
        regions += trace.outlines(_tree(ontology, on_sides))
    return SectionOutlines(
        section_id=record.id,
        file_size=frame.file_size,
        regions=regions,
        hemispheres={} if split else _hemispheres(labelled.labels, labelled.left, scale),
    )


@dataclass(frozen=True)
class Outlined(Generic[_T]):
    """One section of an export that writes outlines: *value* is what its writer made of them,
    None with *reason* when its record or image file could not be read."""

    value: _T | None = None
    reason: str = ""


OUTLINE_BYTES_PER_WORKING_PX = 96


def _outline_bytes(placed: Placed, record: SectionRecord) -> int:
    """The memory tracing *record* holds at most: its maps, keys, masks and the nearest pixel
    inside the atlas of each pixel on its working grid, about
    :data:`OUTLINE_BYTES_PER_WORKING_PX` per pixel; 0 when its file's header does not say its
    size."""
    try:
        sized = working_size(placed.workspace.image_path(record.id))
    except IMAGE_FAILURES:
        return 0
    if sized is None:
        return 0
    (width, height), _factor = sized
    return width * height * OUTLINE_BYTES_PER_WORKING_PX


def outline_sections(
    placed: Placed,
    records: list[SectionRecord],
    write: Callable[[SectionRecord, SectionOutlines], _T],
    *,
    split: bool,
) -> list[Outlined[_T]]:
    """Trace each of *records* (each hemisphere apart when *split*, see
    :func:`section_outlines`) and hand its outlines to *write*, the sections side by side on
    the machine's cores; the outcomes in the order of *records*.

    ``placed.progress`` hears ``(0, total)`` first and ``(done, total)`` as each section is
    written, whichever finishes first. An error of *write* is raised once every section is done.
    """
    total = len(records)
    cost = sections_cost(max(_outline_bytes(placed, record) for record in records))
    lock = threading.Lock()
    finished = 0
    placed.progress(0, total)
    ontology_of(placed.workspace.atlas)

    def work(record: SectionRecord) -> Outlined[_T]:
        nonlocal finished
        try:
            outlines = section_outlines(placed, record, split=split)
        except (OSError, ValueError) as exc:
            outcome: Outlined[_T] = Outlined(None, str(exc))
        else:
            outcome = Outlined(write(record, outlines))
        with lock:
            finished += 1
            placed.progress(finished, total)
        return outcome

    return executor.map(work, records, cost=cost)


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
        """The grid of *labels* with the pixels in *left* on the left, keyed once per run of
        pixels of one region and side."""
        flat = labels.ravel()
        side = left.ravel()
        starts = np.empty(flat.shape, dtype=bool)
        starts[0] = True
        np.not_equal(flat[1:], flat[:-1], out=starts[1:])
        starts[1:] |= side[1:] != side[:-1]
        first = np.flatnonzero(starts)
        ids = np.unique(flat[first])
        run_keys = np.searchsorted(ids, flat[first]) * 2 + side[first] + 1
        keys = np.repeat(
            run_keys.astype(np.min_scalar_type(2 * len(ids) + 1)),
            np.diff(first, append=flat.size),
        ).reshape(labels.shape)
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


@dataclass(frozen=True)
class _Pixels:
    """The pixels of some regions on one side: *mask* over rows ``top:bottom`` and columns
    ``left:right`` of the grid."""

    top: int
    bottom: int
    left: int
    right: int
    mask: np.ndarray


@dataclass
class _Tracer:
    """The regions of *grid* on its *sides* (one hemisphere, or both). A region's pixels are
    those of its own id and of its subregions, put together from the subregions' masks, so
    every mask is made in the window its pixels span on those sides."""

    ontology: Ontology
    grid: _KeyedGrid
    sides: tuple[str, ...]
    scale: tuple[float, float]

    def _own(self, sid: int) -> _Pixels | None:
        """The pixels of region *sid*'s own id on these sides, if it has any."""
        index = self.grid.place.get(sid)
        if index is None:
            return None
        held = [
            (side, box)
            for side in self.sides
            if (box := self.grid.side_boxes(side)[index])[1] > box[0]
        ]
        if not held:
            return None
        top, left = min(int(box[0]) for _s, box in held), min(int(box[2]) for _s, box in held)
        bottom, right = max(int(box[1]) for _s, box in held), max(int(box[3]) for _s, box in held)
        window = self.grid.keys[top:bottom, left:right]
        mask = np.zeros(window.shape, dtype=bool)
        for side, _box in held:
            mask |= window == 1 + 2 * index + self.grid.left_bit(side)
        return _Pixels(top, bottom, left, right, mask)

    def pixels(
        self, sid: int, tree: dict[int, list[int]], found: dict[int, list[Polygon]]
    ) -> _Pixels | None:
        """The pixels of region *sid* and its subregions in *tree*, with the polygons of each
        of them added to *found*."""
        parts = [
            held
            for child in tree.get(sid, [])
            if (held := self.pixels(child, tree, found)) is not None
        ]
        own = self._own(sid)
        if own is not None:
            parts.append(own)
        if not parts:
            found[sid] = []
            return None
        if len(parts) == 1:
            whole = parts[0]
        else:
            top, left = min(part.top for part in parts), min(part.left for part in parts)
            bottom, right = max(part.bottom for part in parts), max(part.right for part in parts)
            mask = np.zeros((bottom - top, right - left), dtype=bool)
            for part in parts:
                mask[part.top - top : part.bottom - top, part.left - left : part.right - left] |= (
                    part.mask
                )
            whole = _Pixels(top, bottom, left, right, mask)
        found[sid] = rings(whole.mask, self.scale, (whole.left, whole.top))
        return whole

    def under(
        self, parent: int, tree: dict[int, list[int]], polygons: dict[int, list[Polygon]]
    ) -> list[RegionOutline]:
        """The outlines of *parent*'s children in *tree*, each holding its own, from the
        *polygons* each region has."""
        found: list[RegionOutline] = []
        for sid in tree.get(parent, []):
            if not polygons[sid]:
                continue
            found.append(
                RegionOutline(
                    region_id=sid,
                    parent_id=int(self.ontology.parent.get(sid, 0)),
                    acronym=self.ontology.acronym[sid],
                    name=self.ontology.name[sid],
                    side=self.sides[0] if len(self.sides) == 1 else "",
                    colour=self.ontology.colour[sid],
                    polygons=polygons[sid],
                    children=self.under(sid, tree, polygons),
                )
            )
        return found

    def outlines(self, tree: dict[int, list[int]]) -> list[RegionOutline]:
        """The outlines of every region in *tree* on this side, the top regions first."""
        polygons: dict[int, list[Polygon]] = {}
        for sid in tree.get(0, []):
            self.pixels(sid, tree, polygons)
        return self.under(0, tree, polygons)
