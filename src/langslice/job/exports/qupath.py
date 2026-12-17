"""A job's atlas regions as QuPath annotations: GeoJSON per image of a QuPath project.

Each placed section's regions are traced on its working copy and written in the pixels of
its image file at full resolution (QuPath's coordinates: x right, y down from the top left
corner), so they land on the image QuPath opens. A section converted from a QuPath project's
image (:mod:`langslice.job.converting`) goes back into that project, beside the image's own
data (``data/<entry>/langslice-regions.geojson``); every other section goes into a QuPath
project of its own, ``exports/qupath/project.qpproj``, whose images are the section files.
Each project gets the script ``scripts/LangSlice regions.groovy``, which QuPath lists under
Automate > Project scripts: run for the project, it puts each image's regions on it.

Regions nest as the atlas ontology does: an annotation classed ``LangSlice`` holds each
hemisphere's root region, each region its subregions, every one named by its acronym and
classed ``Left: <acronym>`` or ``Right: <acronym>`` in the atlas colour, with measurements
``ID`` and ``Parent ID`` (the atlas ids), as ABBA's QuPath extension writes them.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.maps.section_maps import (
    SectionMaps,
    placement_problem,
    section_frame,
    section_maps,
)
from langslice.core.pictures.layers import atlas_facts
from langslice.job.converting import converted_from
from langslice.job.exports.exporter import Placed, Written, nothing_placed
from langslice.job.imports.qupath import QUPATH_PROJECT_FILE, uri_path
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord

REGIONS_FILE = "langslice-regions.geojson"
SCRIPT_FILE = "LangSlice regions.groovy"
TOP_CLASS = "LangSlice"
QUPATH_VERSION = "0.5.1"
SIDES = ("Left", "Right")
IMPORT_SCRIPT = """\
import qupath.lib.io.PathIO
import java.nio.file.Files

def entry = getProjectEntry()
def regions = entry.getEntryPath().resolve('langslice-regions.geojson')
if (!Files.exists(regions)) {
    println "LangSlice placed no regions on ${entry.getImageName()}"
    return
}
def hierarchy = getCurrentHierarchy()
def earlier = hierarchy.getRootObject().getChildObjects().findAll {
    it.isAnnotation() && it.getPathClass() != null && it.getPathClass().getName() == 'LangSlice'
}
hierarchy.removeObjects(earlier, false)
hierarchy.addObjects(PathIO.readObjects(regions))
fireHierarchyUpdate()
println "LangSlice regions put on ${entry.getImageName()}"
"""


@dataclass(frozen=True)
class Outlines:
    """How regions are traced: rings simplified to ``tolerance_px`` working pixels, and
    pieces smaller than ``min_area_px`` working pixels left out."""

    tolerance_px: float = 0.75
    min_area_px: float = 4.0


OUTLINES = Outlines()


def _rings(mask: np.ndarray, scale: tuple[float, float]) -> list[list[list[list[float]]]]:
    """GeoJSON polygons (outer ring, then its holes) of *mask*, in file pixels."""
    contours, hierarchy = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []

    def ring(contour: np.ndarray) -> list[list[float]] | None:
        if cv2.contourArea(contour) < OUTLINES.min_area_px:
            return None
        simple = cv2.approxPolyDP(contour, OUTLINES.tolerance_px, True).reshape(-1, 2)
        if len(simple) < 3:
            return None
        points = [
            [round((float(x) + 0.5) * scale[0], 2), round((float(y) + 0.5) * scale[1], 2)]
            for x, y in simple
        ]
        return [*points, points[0]]

    polygons: list[list[list[list[float]]]] = []
    links = hierarchy[0]
    for index, link in enumerate(links):
        if link[3] != -1:
            continue
        outer = ring(contours[index])
        if outer is None:
            continue
        holes: list[list[list[float]]] = []
        child = int(link[2])
        while child != -1:
            hole = ring(contours[child])
            if hole is not None:
                holes.append(hole)
            child = int(links[child][0])
        polygons.append([outer, *holes])
    return polygons


def _feature(
    polygons: list[list[list[list[float]]]],
    name: str,
    classification: Any,
    measurements: dict[str, float],
    children: list[dict[str, Any]],
) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "objectType": "annotation",
        "name": name,
        "classification": classification,
        "isLocked": True,
    }
    if measurements:
        properties["measurements"] = measurements
    if children:
        properties["childObjects"] = children
    return {
        "type": "Feature",
        "id": str(uuid.uuid4()),
        "geometry": {"type": "MultiPolygon", "coordinates": polygons},
        "properties": properties,
    }


def _left_of(placed: Placed, maps: SectionMaps) -> np.ndarray:
    """Which working pixels lie in the animal's left hemisphere."""
    atlas = placed.workspace.atlas
    resolution = np.asarray(atlas_facts(atlas)["resolution_um"], dtype=np.float64)
    inside = maps.labels > 0
    left = np.zeros(maps.labels.shape, dtype=bool)
    if inside.any():
        voxels = (maps.coords[inside].astype(np.float64) / resolution).T
        left[inside] = AtlasPlanes.at(atlas, "coronal", 0.0).left_of_voxels(voxels)
    return left


def section_regions(
    placed: Placed, record: SectionRecord, atlas_name: str
) -> tuple[dict[str, Any], int]:
    """One section's regions as a GeoJSON FeatureCollection, with how many regions it holds."""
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
    left = _left_of(placed, maps)
    count = 0
    sides: list[dict[str, Any]] = []
    for side in SIDES:
        here = (maps.labels > 0) & (left if side == "Left" else ~left)
        on_side = [int(sid) for sid in np.unique(maps.labels[here]) if int(sid) in ontology]
        if not on_side:
            continue
        trace = _Tracer(ontology, present, compact, here, side, scale)
        sides += trace.under(0, _tree(ontology, on_side))
        count += trace.made
    top = _feature(_rings(maps.labels > 0, scale), atlas_name, TOP_CLASS, {}, sides)
    return {"type": "FeatureCollection", "features": [top]}, count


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
    """The features of one hemisphere: *compact* indexes *present* (the ids on the grid)."""

    ontology: Ontology
    present: np.ndarray
    compact: np.ndarray
    side_mask: np.ndarray
    side: str
    scale: tuple[float, float]
    made: int = 0

    def mask(self, sid: int) -> np.ndarray:
        """The pixels of region *sid* and its subregions on this side."""
        within = np.isin(self.present, [sid, *self.ontology.descendants(sid)])
        return within[self.compact] & self.side_mask

    def under(self, parent: int, tree: dict[int, list[int]]) -> list[dict[str, Any]]:
        """The features of *parent*'s children in *tree*, each holding its own."""
        features: list[dict[str, Any]] = []
        for sid in tree.get(parent, []):
            polygons = _rings(self.mask(sid), self.scale)
            if not polygons:
                continue
            acronym = self.ontology.acronym[sid]
            self.made += 1
            features.append(
                _feature(
                    polygons,
                    acronym,
                    {"names": [self.side, acronym], "color": list(self.ontology.colour[sid])},
                    {"ID": float(sid), "Parent ID": float(self.ontology.parent.get(sid, 0))},
                    self.under(sid, tree),
                )
            )
        return features


def _file_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _new_entries(project_file: Path, images: list[Path]) -> dict[str, int]:
    """Write *project_file* (a QuPath project) listing *images*, keeping the images and data
    of the project already there; each image's entry id by its file."""
    now = int(time.time() * 1000)
    data: dict[str, Any] = {
        "version": QUPATH_VERSION,
        "createTimestamp": now,
        "modifyTimestamp": now,
        "lastID": 0,
        "images": [],
    }
    if project_file.is_file():
        data = json.loads(project_file.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = list(data.get("images") or [])
    known: dict[str, int] = {}
    for entry in entries:
        builder = entry.get("serverBuilder") or {}
        found = uri_path(str(builder.get("uri") or ""))
        if found is not None:
            known[str(found.resolve())] = int(entry.get("entryID") or 0)
    last = max([int(data.get("lastID") or 0), *known.values()])
    for image in images:
        key = str(image.resolve())
        if key in known:
            continue
        last += 1
        known[key] = last
        entries.append(
            {
                "serverBuilder": {"builderType": "uri", "uri": _file_uri(image), "args": []},
                "entryID": last,
                "imageName": image.name,
                "metadata": {},
            }
        )
    data.update(images=entries, lastID=last, modifyTimestamp=now, uri=_file_uri(project_file))
    project_file.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(project_file, "w") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    return {str(image.resolve()): known[str(image.resolve())] for image in images}


def _write_script(project_folder: Path) -> Path:
    script = project_folder / "scripts" / SCRIPT_FILE
    script.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(script, "w") as handle:
        handle.write(IMPORT_SCRIPT)
    return script


@dataclass(frozen=True)
class QuPath:
    """Each placed section's atlas regions as QuPath annotations (see the module text).

    Attributes
    ----------
    sections
        The ids of the sections written (every placed section when empty).
    """

    name: str = "qupath"
    label: str = "QuPath project (.qpproj)"
    about: str = (
        "Each section's atlas regions as QuPath annotations, to measure per region; load them "
        "with Automate > Project scripts > LangSlice regions."
    )
    menu: bool = True
    slow: str = ""
    sections: tuple[str, ...] = ()

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the regions and projects (``PRECONDITION`` when no section is placed)."""
        started = time.perf_counter()
        own = out / "qupath" / QUPATH_PROJECT_FILE
        chosen = set(self.sections)
        atlas_name = str(atlas_facts(placed.workspace.atlas).get("name") or "atlas")
        skipped: list[dict[str, str]] = []
        placed_ids: list[str] = []
        back: dict[Path, list[tuple[str, int]]] = {}
        mine: list[tuple[str, Path]] = []
        for record in placed.state.in_order():
            if chosen and record.id not in chosen:
                continue
            problem = placement_problem(placed.state, record)
            if problem is not None:
                skipped.append({"id": record.id, "reason": problem})
                continue
            image = Path(placed.workspace.image_path(record.id))
            held = converted_from(image)
            if held is not None and held.qupath_project and held.qupath_entry is not None:
                back.setdefault(Path(held.qupath_project), []).append(
                    (record.id, held.qupath_entry)
                )
            else:
                mine.append((record.id, image))
            placed_ids.append(record.id)
        if not placed_ids:
            raise nothing_placed(skipped)
        projects = [*back, *([own] if mine else [])]
        if not placed.persist:
            return Written(
                path=str(projects[0]), sections=placed_ids, skipped=skipped, written=False
            )
        targets: dict[Path, list[tuple[str, int]]] = dict(back)
        if mine:
            ids = _new_entries(own, [image for _sid, image in mine])
            targets[own] = [(sid, ids[str(image.resolve())]) for sid, image in mine]
        files: list[tuple[str, str]] = []
        written: list[str] = []
        regions = 0
        by_id = {record.id: record for record in placed.state.in_order()}
        for project, entries in targets.items():
            files.append((str(project), "qupath_project"))
            files.append((str(_write_script(project.parent)), "qupath_script"))
            for section_id, entry in entries:
                try:
                    collection, count = section_regions(placed, by_id[section_id], atlas_name)
                except (OSError, ValueError) as exc:
                    skipped.append({"id": section_id, "reason": str(exc)})
                    continue
                path = project.parent / "data" / str(entry) / REGIONS_FILE
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json_atomic(path, collection, indent=None)
                files.append((str(path), "qupath_regions"))
                written.append(section_id)
                regions += count
        return Written(
            path=str(projects[0]),
            message=f"{len(written)} sections, {regions} regions",
            files=files,
            sections=written,
            skipped=skipped,
            seconds=time.perf_counter() - started,
            facts={"projects": [str(project) for project in projects]},
        )
