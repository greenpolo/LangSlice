"""A job's atlas regions in a QuPath project, as ABBA writes them, for QuPath's ABBA extension.

Each placed section's regions are traced on its working copy over both hemispheres at once
(:mod:`langslice.job.exports.region_outlines`) and written in the pixels of its image file at
full resolution (QuPath's coordinates: x right, y down from the top left corner), so they land
on the image QuPath opens. A section converted from a QuPath project's image
(:mod:`langslice.job.converting`) goes back into that project, beside the image's own data;
every other section goes into a QuPath project of its own, ``exports/qupath/project.qpproj``,
whose images are the section files.

The files are the ones ABBA's "Export registrations to QuPath project" writes, named for the
atlas as ABBA names a BrainGlobe atlas, ``<atlas>@<version>`` (``allen_mouse_25um@3.1``):

- ``<atlas>-Ontology.json`` beside the ``.qpproj``: the atlas ontology, each region's ``id``,
  ``acronym`` and ``name`` and its colour.
- ``data/<entry>/ABBA-RoiSet-<atlas>.zip`` per image: an ImageJ ROI set with one ROI per
  region on the section, every region above it up to the ontology's root included, named by
  its atlas id and holding the region and its subregions on both hemispheres; and the ROIs
  ``Left`` and ``Right``, each hemisphere's outline.
- ``data/<entry>/ABBA-Transform-<atlas>.json`` per image: the map from an atlas point (x
  left-right, y dorsal-ventral, z anterior-posterior, millimetres from the centre of the atlas
  volume's first voxel) to the image's pixels, as ABBA's typed transform chain. A linear
  placement is one affine; a deformation is a thin-plate spline in the section's plane between
  two affines, fitted to it (:func:`~langslice.job.exports.abba.world_landmarks`) and written
  only when it stays within :attr:`TransformFit.max_error_um` of the deformation.

``Extensions > ABBA > Load Atlas Annotations into Open Image`` (or
``AtlasTools.loadWarpedAtlasAnnotations``) builds the annotations from the ROI set and the
ontology; the extension's atlas-coordinate script reads the transform.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.pictures.layers import atlas_facts
from langslice.job.converting import converted_from
from langslice.job.exports.abba import world_landmarks
from langslice.job.exports.exporter import ExportGroup, Placed, Written, nothing_placed
from langslice.job.exports.fiji import outline_roi, write_roi_set
from langslice.job.exports.region_outlines import SectionOutlines, outline_sections
from langslice.job.imports.qupath import QUPATH_PROJECT_FILE, uri_path
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from roifile import ImagejRoi

    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord

QUPATH_VERSION = "0.5.1"
HEMISPHERE_COLOUR = (255, 255, 255)
UM_PER_MM = 1000.0


@dataclass(frozen=True)
class TransformFit:
    """How a deformation becomes the transform file's thin-plate spline. The spline's landmark
    pairs are placed until it is ``tolerance_mm`` from the deformation
    (:func:`~langslice.job.exports.abba.world_landmarks`); measured at held-out points on the
    tissue, a spline farther than ``max_error_um`` from the deformation at any of them is not
    written, so the extension never reads an atlas point farther off than that."""

    tolerance_mm: float = 0.005
    max_error_um: float = 10.0


TRANSFORM_FIT = TransformFit()


def atlas_name(atlas: Any) -> str:
    """The atlas as ABBA names a BrainGlobe atlas: ``<name>@<version>``."""
    facts = atlas_facts(atlas)
    name = str(facts.get("name") or "atlas")
    version = facts.get("version")
    return f"{name}@{version}" if version else name


def roi_set_file(atlas: str) -> str:
    """The ROI set's file name in an image's data folder."""
    return f"ABBA-RoiSet-{atlas}.zip"


def transform_file(atlas: str) -> str:
    """The transform's file name in an image's data folder."""
    return f"ABBA-Transform-{atlas}.json"


def ontology_file(atlas: str) -> str:
    """The ontology's file name beside the ``.qpproj``."""
    return f"{atlas}-Ontology.json"


def _node(ontology: Ontology, sid: int) -> dict[str, Any]:
    return {
        "id": sid,
        "color": [*ontology.colour[sid], 255],
        "data": {"name": ontology.name[sid], "acronym": ontology.acronym[sid], "id": str(sid)},
        "children": [_node(ontology, child) for child in ontology.children(sid)],
    }


def ontology_record(ontology: Ontology, atlas: str) -> dict[str, Any]:
    """The ontology as ABBA's ``<atlas>-Ontology.json`` holds it, named *atlas*.
    ``ValueError`` for an ontology without exactly one root."""
    roots = [sid for sid in ontology.order if not ontology.parent[sid]]
    if len(roots) != 1:
        raise ValueError(f"the atlas ontology has {len(roots)} roots; ABBA's holds one")
    return {"name": atlas, "namingProperty": "acronym", "root": _node(ontology, roots[0])}


def region_rois(outlines: SectionOutlines) -> list[ImagejRoi]:
    """A section's ROI set as ABBA writes it: one ROI per region named by its atlas id, then
    ``Left`` and ``Right``."""
    rois = [
        outline_roi(region.polygons, str(region.region_id), region.colour)
        for region in outlines.walk()
    ]
    rois += [
        outline_roi(polygons, side, HEMISPHERE_COLOUR)
        for side, polygons in outlines.hemispheres.items()
        if polygons
    ]
    return rois


def _affine(matrix: np.ndarray) -> dict[str, Any]:
    """A 3x4 matrix as imglib2's ``AffineTransform3D`` (row-packed)."""
    return {"type": "AffineTransform3D", "affinetransform3d": np.ravel(matrix[:3]).tolist()}


def _homogeneous(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([matrix[:3, :4], [0.0, 0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class PlaneFrame:
    """A section's plane in ABBA's atlas millimetres (x, y, z the atlas's axes 2, 1, 0), with
    the image's pixels on it (QuPath's: a pixel spanning one unit from its top left corner).

    ``to_plane`` (3x4) takes an atlas point to ``(u, v, w)``: millimetres along the plane's
    orthonormal axes from the plane's point at pixel ``(0, 0)``, and off it. ``pixel_to_plane``
    (3x3) takes a pixel ``[x, y, 1]`` to ``(u, v)`` by the linear placement.
    """

    to_plane: np.ndarray
    pixel_to_plane: np.ndarray
    mm_per_px: float

    @classmethod
    def of(cls, frame: SectionFrame) -> PlaneFrame:
        """The plane of *frame*'s linear placement."""
        to_um = np.asarray(frame.pixel_to_atlas_um(), dtype=np.float64)
        to_mm = to_um[::-1] / UM_PER_MM
        along_x, along_y = to_mm[:, 1], to_mm[:, 0]
        origin = to_mm[:, 2] - 0.5 * (along_x + along_y)
        first = along_x / np.linalg.norm(along_x)
        second = along_y - (along_y @ first) * first
        second /= np.linalg.norm(second)
        axes = np.stack([first, second, np.cross(first, second)])
        to_plane = np.column_stack([axes, -axes @ origin])
        pixel_to_plane = np.array(
            [
                [along_x @ first, along_y @ first, 0.0],
                [along_x @ second, along_y @ second, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        return cls(to_plane, pixel_to_plane, float(np.linalg.norm(along_x)))

    def plane_to_pixel(self) -> np.ndarray:
        """3x4: ``(u, v, w)`` to the pixel ``(x, y)``, with ``w`` in pixels as the third."""
        inverse = np.linalg.inv(self.pixel_to_plane)
        matrix = np.zeros((3, 4))
        matrix[:2, :2] = inverse[:2, :2]
        matrix[:2, 3] = inverse[:2, 2]
        matrix[2, 2] = 1.0 / self.mm_per_px
        return matrix

    def index_to_plane(self, frame: SectionFrame) -> tuple[np.ndarray, np.ndarray]:
        """``(file_to_world, native_to_world)`` of :func:`world_landmarks` on this plane: file
        pixel indices (a pixel's centre at its index) and native atlas-plane pixels to ``(u, v)``.
        """
        index_to_pixel = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        file_to_world = self.pixel_to_plane @ index_to_pixel
        native_to_world = file_to_world @ np.linalg.inv(frame.file_to_native())
        return file_to_world, native_to_world


@dataclass(frozen=True)
class SectionTransform:
    """A section's transform file, or None with *reason*; *error_um* the spline's distance from
    the deformation (median, 99th percentile, most) when it has one."""

    record: dict[str, Any] | None
    reason: str = ""
    error_um: dict[str, float] | None = None


def _sequence(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """*steps* as imglib2's ``InvertibleRealTransformSequence``, applied in order."""
    record: dict[str, Any] = {"type": "InvertibleRealTransformSequence", "size": len(steps)}
    for index, step in enumerate(steps):
        record[f"realTransform_{index}"] = step
    return record


def section_transform(frame: SectionFrame, warp: DeformableRecord | None) -> SectionTransform:
    """The atlas-to-pixel transform of a section (see the module text)."""
    plane = PlaneFrame.of(frame)
    if warp is None:
        return SectionTransform(
            _sequence([_affine(plane.plane_to_pixel() @ _homogeneous(plane.to_plane))])
        )
    file_to_world, native_to_world = plane.index_to_plane(frame)
    marks = world_landmarks(
        frame, warp, file_to_world, native_to_world, tolerance_mm=TRANSFORM_FIT.tolerance_mm
    )
    atlas = marks.accuracy.atlas
    error = {
        "median": round(atlas.median_mm * UM_PER_MM, 2),
        "p99": round(atlas.p99_mm * UM_PER_MM, 2),
        "max": round(atlas.max_mm * UM_PER_MM, 2),
    }
    if atlas.max_mm * UM_PER_MM > TRANSFORM_FIT.max_error_um:
        reason = f"its warp as a spline is up to {error['max']:.0f} µm from LangSlice's"
        return SectionTransform(None, reason, error)
    spline = {
        "type": "ThinplateSplineTransform",
        "srcPts": np.asarray(marks.target_mm).T.tolist(),
        "tgtPts": np.asarray(marks.source_mm).T.tolist(),
    }
    steps = [
        _affine(plane.to_plane),
        {
            "type": "InvertibleWrapped2DTransformAs3D",
            "wrappedTransform": {
                "type": "WrappedIterativeInvertibleRealTransform",
                "wrappedTransform": spline,
            },
        },
        _affine(plane.plane_to_pixel()),
    ]
    return SectionTransform(_sequence(steps), error_um=error)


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


@dataclass(frozen=True)
class _EntryFiles:
    """What one image's data folder got: its ROI count, and its transform or why not."""

    regions: int
    transform: SectionTransform


@dataclass(frozen=True)
class QuPath:
    """Each placed section's atlas regions in a QuPath project, as ABBA writes them (see the
    module text).

    Attributes
    ----------
    sections
        The ids of the sections written (every placed section when empty).
    """

    name: str = "qupath"
    label: str = "QuPath project (.qpproj)"
    about: str = (
        "Opens in QuPath with ABBA's extension: Extensions > ABBA > Load Atlas Annotations "
        "into Open Image puts each section's atlas regions on it."
    )
    group: ExportGroup | None = ExportGroup.ANALYSE
    slow: str = (
        "Each warp becomes a spline for the atlas coordinates; a large brain can take a minute."
    )
    sections: tuple[str, ...] = ()

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the regions, transforms, ontologies and projects (``PRECONDITION`` when no
        section is placed; ``BAD_ARGUMENT`` for an atlas whose ontology has several roots)."""
        started = time.perf_counter()
        own = out / "qupath" / QUPATH_PROJECT_FILE
        chosen = set(self.sections)
        atlas = atlas_name(placed.workspace.atlas)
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
        ontology = ontology_record(ontology_of(placed.workspace.atlas), atlas)
        targets: dict[Path, list[tuple[str, int]]] = dict(back)
        if mine:
            ids = _new_entries(own, [image for _sid, image in mine])
            targets[own] = [(sid, ids[str(image.resolve())]) for sid, image in mine]
        by_id = {record.id: record for record in placed.state.in_order()}
        folders = {
            section_id: project.parent / "data" / str(entry)
            for project, entries in targets.items()
            for section_id, entry in entries
        }

        def write_entry(record: SectionRecord, outlines: SectionOutlines) -> _EntryFiles:
            folder = folders[record.id]
            regions = write_roi_set(folder / roi_set_file(atlas), region_rois(outlines))
            frame = section_frame(placed.state, placed.workspace, record)
            transform = section_transform(frame, placed.warp(record)[0])
            path = folder / transform_file(atlas)
            if transform.record is None:
                path.unlink(missing_ok=True)
            else:
                write_json_atomic(str(path), transform.record)
            return _EntryFiles(regions, transform)

        traced = outline_sections(
            placed, [by_id[section_id] for section_id in folders], write_entry, split=False
        )
        outcomes = dict(zip(folders, traced, strict=True))
        files: list[tuple[str, str]] = []
        written: list[str] = []
        regions = 0
        unmapped: list[dict[str, str]] = []
        errors: dict[str, dict[str, float]] = {}
        for project, entries in targets.items():
            ontology_path = project.parent / ontology_file(atlas)
            write_json_atomic(str(ontology_path), ontology)
            files.append((str(project), "qupath_project"))
            files.append((str(ontology_path), "qupath_ontology"))
            for section_id, _entry in entries:
                outcome = outcomes[section_id]
                if outcome.value is None:
                    skipped.append({"id": section_id, "reason": outcome.reason})
                    continue
                folder = folders[section_id]
                files.append((str(folder / roi_set_file(atlas)), "qupath_regions"))
                transform = outcome.value.transform
                if transform.record is None:
                    unmapped.append({"id": section_id, "reason": transform.reason})
                else:
                    files.append((str(folder / transform_file(atlas)), "qupath_transform"))
                if transform.error_um is not None:
                    errors[section_id] = transform.error_um
                written.append(section_id)
                regions += outcome.value.regions
        return Written(
            path=str(projects[0]),
            message=f"{len(written)} sections, {regions} regions, atlas {atlas}",
            files=files,
            sections=written,
            skipped=skipped,
            seconds=time.perf_counter() - started,
            facts={
                "projects": [str(project) for project in projects],
                "atlas": atlas,
                "no_transform": unmapped,
                "warp_error_um": errors,
            },
        )
