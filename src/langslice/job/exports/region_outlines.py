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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy import ndimage

from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.maps.section_maps import SectionMaps, section_frame, section_maps
from langslice.core.pictures.layers import atlas_facts

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.workspace import Workspace
    from langslice.job.exports.exporter import Placed

SIDES = ("Left", "Right")
Ring = list[list[float]]
Polygon = list[Ring]


@dataclass(frozen=True)
class Outlines:
    """How regions are traced: rings simplified to ``tolerance_px`` working pixels, and
    pieces smaller than ``min_area_px`` working pixels left out."""

    tolerance_px: float = 0.75
    min_area_px: float = 4.0


OUTLINES = Outlines()


@dataclass(frozen=True)
class RegionOutline:
    """One region on one hemisphere of a section.

    ``polygons`` are its pieces in file pixels, each an outer ring and then its holes, every
    ring closed (its last point its first); ``children`` its subregions on the section.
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


def rings(
    mask: np.ndarray, scale: tuple[float, float], origin: tuple[int, int] = (0, 0)
) -> list[Polygon]:
    """The polygons (outer ring, then its holes) of *mask*, a window of the working grid whose
    top left pixel is *origin* ``(x, y)``, in file pixels."""
    contours, hierarchy = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []

    def ring(contour: np.ndarray) -> Ring | None:
        if cv2.contourArea(contour) < OUTLINES.min_area_px:
            return None
        simple = cv2.approxPolyDP(contour, OUTLINES.tolerance_px, True).reshape(-1, 2)
        if len(simple) < 3:
            return None
        points = [
            [
                round((float(x) + origin[0] + 0.5) * scale[0], 2),
                round((float(y) + origin[1] + 0.5) * scale[1], 2),
            ]
            for x, y in simple
        ]
        return [*points, points[0]]

    polygons: list[Polygon] = []
    links = hierarchy[0]
    for index, link in enumerate(links):
        if link[3] != -1:
            continue
        outer = ring(contours[index])
        if outer is None:
            continue
        holes: list[Ring] = []
        child = int(link[2])
        while child != -1:
            hole = ring(contours[child])
            if hole is not None:
                holes.append(hole)
            child = int(links[child][0])
        polygons.append([outer, *holes])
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
    present, compact = np.unique(maps.labels, return_inverse=True)
    compact = compact.reshape(maps.labels.shape)
    left = left_of(placed.workspace, maps)
    boxes = ndimage.find_objects(compact + 1)
    regions: list[RegionOutline] = []
    for side in SIDES:
        here = (maps.labels > 0) & (left if side == "Left" else ~left)
        on_side = [int(sid) for sid in np.unique(maps.labels[here]) if int(sid) in ontology]
        if not on_side:
            continue
        trace = _Tracer(ontology, present, compact, boxes, here, side, scale)
        regions += trace.under(0, _tree(ontology, on_side))
    return SectionOutlines(
        section_id=record.id,
        file_size=frame.file_size,
        inside=rings(maps.labels > 0, scale),
        regions=regions,
    )


def _tree(ontology: Ontology, present: list[int]) -> dict[int, list[int]]:
    """The regions *present* with every ancestor, as children by parent (0 for the top)."""
    held = set(present)
    for sid in present:
        held.update(ontology.ancestors(sid))
    below: dict[int, list[int]] = {}
    for sid in sorted(held, key=lambda region: (ontology.depth[region], region)):
        below.setdefault(ontology.parent.get(sid, 0), []).append(sid)
    return below


@dataclass
class _Tracer:
    """The regions of one hemisphere: *compact* indexes *present* (the ids on the grid),
    *boxes* the window of each index (:func:`scipy.ndimage.find_objects`), so a region is
    traced in the window its pixels span."""

    ontology: Ontology
    present: np.ndarray
    compact: np.ndarray
    boxes: list[tuple[slice, slice] | None]
    side_mask: np.ndarray
    side: str
    scale: tuple[float, float]

    def polygons(self, sid: int) -> list[Polygon]:
        """The outlines of region *sid* and its subregions on this side."""
        within = np.isin(self.present, [sid, *self.ontology.descendants(sid)])
        spans = [self.boxes[index] for index in np.flatnonzero(within)]
        held = [box for box in spans if box is not None]
        if not held:
            return []
        rows = slice(min(box[0].start for box in held), max(box[0].stop for box in held))
        cols = slice(min(box[1].start for box in held), max(box[1].stop for box in held))
        mask = within[self.compact[rows, cols]] & self.side_mask[rows, cols]
        return rings(mask, self.scale, (cols.start, rows.start))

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
