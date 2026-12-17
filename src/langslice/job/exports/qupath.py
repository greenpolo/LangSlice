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

import numpy as np

from langslice.core.maps.section_maps import placement_problem
from langslice.core.pictures.layers import atlas_facts
from langslice.job.converting import converted_from
from langslice.job.exports.exporter import ExportGroup, Placed, Written, nothing_placed
from langslice.job.exports.region_outlines import (
    Polygon,
    RegionOutline,
    SectionOutlines,
    outline_sections,
)
from langslice.job.imports.qupath import QUPATH_PROJECT_FILE, uri_path
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord

REGIONS_FILE = "langslice-regions.geojson"
SCRIPT_FILE = "LangSlice regions.groovy"
TOP_CLASS = "LangSlice"
QUPATH_VERSION = "0.5.1"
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


def _feature(
    polygons: list[Polygon],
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


def _listed(value: object) -> Any:
    """A ring as the lists JSON writes, made as the encoder reaches it so no section's rings
    are held as lists all at once."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _write_regions(path: Path, collection: dict[str, Any]) -> None:
    """Write *collection* as compact JSON to *path*, whole or not at all."""
    with atomic_file(path, "w") as handle:
        handle.write(json.dumps(collection, separators=(",", ":"), default=_listed))


def _region_feature(region: RegionOutline) -> dict[str, Any]:
    return _feature(
        region.polygons,
        region.acronym,
        {"names": [region.side, region.acronym], "color": list(region.colour)},
        {"ID": float(region.region_id), "Parent ID": float(region.parent_id)},
        [_region_feature(child) for child in region.children],
    )


def section_regions(outlines: SectionOutlines, atlas_name: str) -> dict[str, Any]:
    """One section's regions as a GeoJSON FeatureCollection."""
    sides = [_region_feature(region) for region in outlines.regions]
    top = _feature(outlines.inside, atlas_name, TOP_CLASS, {}, sides)
    return {"type": "FeatureCollection", "features": [top]}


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
        "Opens in QuPath with each section's atlas regions as annotations, via Automate > "
        "Project scripts > LangSlice regions."
    )
    group: ExportGroup | None = ExportGroup.ANALYSE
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
        paths = {
            section_id: project.parent / "data" / str(entry) / REGIONS_FILE
            for project, entries in targets.items()
            for section_id, entry in entries
        }

        def write_regions(record: SectionRecord, outlines: SectionOutlines) -> int:
            path = paths[record.id]
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_regions(path, section_regions(outlines, atlas_name))
            return len(outlines.walk())

        traced = outline_sections(
            placed, [by_id[section_id] for section_id in paths], write_regions
        )
        outcomes = dict(zip(paths, traced, strict=True))
        for project, entries in targets.items():
            files.append((str(project), "qupath_project"))
            files.append((str(_write_script(project.parent)), "qupath_script"))
            for section_id, _entry in entries:
                outcome = outcomes[section_id]
                if outcome.value is None:
                    skipped.append({"id": section_id, "reason": outcome.reason})
                    continue
                files.append((str(paths[section_id]), "qupath_regions"))
                written.append(section_id)
                regions += outcome.value
        return Written(
            path=str(projects[0]),
            message=f"{len(written)} sections, {regions} regions",
            files=files,
            sections=written,
            skipped=skipped,
            seconds=time.perf_counter() - started,
            facts={"projects": [str(project) for project in projects]},
        )
