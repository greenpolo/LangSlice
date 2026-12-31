"""A job's atlas regions in a QuPath project, as ABBA writes them, for QuPath's ABBA extension.

Each placed section's regions are traced on its working copy over both hemispheres at once
(:mod:`langslice.job.exports.outlines`) and written in the pixels of its image file at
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
  only when it stays within :data:`MAX_SPLINE_ERROR_UM` of the deformation.

``Extensions > ABBA > Load Atlas Annotations into Open Image`` (or
``AtlasTools.loadWarpedAtlasAnnotations``) builds the annotations from the ROI set and the
ontology; the extension's atlas-coordinate script reads the transform.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.detail import SIDE_NAMES
from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.maps.section_maps import section_frame
from langslice.job.converting import converted_from, full_copy
from langslice.job.exports.abba import world_landmarks
from langslice.job.exports.fiji import outline_roi, write_roi_set
from langslice.job.exports.outlines import SectionOutlines, outline_cost, section_outlines
from langslice.job.exports.placed import (
    UM_PER_MM,
    AtlasFacts,
    ErrorUm,
    Placed,
    QuPathFacts,
    Skipped,
    Written,
    each_section,
    placed_records,
    split,
)
from langslice.job.imports.qupath import QUPATH_PROJECT_FILE, uri_path
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from roifile import ImagejRoi

    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.space import SpacedAtlas
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord

QUPATH_VERSION = "0.5.1"
HEMISPHERE_COLOUR = (255, 255, 255)


SPLINE_TOLERANCE_MM = 0.005
MAX_SPLINE_ERROR_UM = 10.0


def atlas_name(atlas: SpacedAtlas) -> str:
    """The atlas as ABBA names a BrainGlobe atlas: ``<name>@<version>``."""
    facts = AtlasFacts.of(atlas)
    name = facts.name or "atlas"
    return f"{name}@{facts.version}" if facts.version else name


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
        outline_roi(polygons, SIDE_NAMES[side], HEMISPHERE_COLOUR)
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
class Transform:
    """A section's transform file, and the spline's distance from the deformation when it has
    one."""

    record: dict[str, Any]
    error_um: ErrorUm | None = None


@dataclass(frozen=True)
class NoTransform(Skipped):
    """A section whose warp as a spline is too far from the deformation for its transform file."""

    error_um: ErrorUm | None = None


def _sequence(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """*steps* as imglib2's ``InvertibleRealTransformSequence``, applied in order."""
    record: dict[str, Any] = {"type": "InvertibleRealTransformSequence", "size": len(steps)}
    for index, step in enumerate(steps):
        record[f"realTransform_{index}"] = step
    return record


def section_transform(
    frame: SectionFrame, warp: DeformableRecord | None
) -> Transform | NoTransform:
    """The atlas-to-pixel transform of a section (see the module text); a deformation whose
    spline is farther than :data:`MAX_SPLINE_ERROR_UM` from it at any held-out tissue point has
    none, so the extension never reads an atlas point farther off than that."""
    plane = PlaneFrame.of(frame)
    if warp is None:
        return Transform(
            _sequence([_affine(plane.plane_to_pixel() @ _homogeneous(plane.to_plane))])
        )
    file_to_world, native_to_world = plane.index_to_plane(frame)
    marks = world_landmarks(
        frame, warp, file_to_world, native_to_world, tolerance_mm=SPLINE_TOLERANCE_MM
    )
    atlas = marks.accuracy.atlas
    error = ErrorUm.of_mm(atlas.median_mm, atlas.p99_mm, atlas.max_mm)
    if error.max > MAX_SPLINE_ERROR_UM:
        reason = f"its warp as a spline is up to {error.max:.0f} µm from LangSlice's"
        return NoTransform(frame.section_id, reason, error)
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
    return Transform(_sequence(steps), error_um=error)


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
class QuPathTarget:
    """Where one section goes: its QuPath project and its image's entry there."""

    record: SectionRecord
    project: Path
    entry: int

    @property
    def folder(self) -> Path:
        """The image's data folder in its project."""
        return self.project.parent / "data" / str(self.entry)


def _targets(stack: Placed, records: list[SectionRecord]) -> list[QuPathTarget]:
    """Each section's project and entry: the QuPath project its image was converted from, else
    ``exports/qupath/project.qpproj``, where its image is listed when it is not yet."""
    own = stack.out / "qupath" / QUPATH_PROJECT_FILE
    targets: list[QuPathTarget] = []
    mine: list[tuple[SectionRecord, Path]] = []
    for record in records:
        image = Path(stack.workspace.image_path(record.id))
        held = converted_from(image)
        if held is not None and held.qupath_project and held.qupath_entry is not None:
            targets.append(QuPathTarget(record, Path(held.qupath_project), held.qupath_entry))
        else:
            mine.append((record, full_copy(image)))
    if mine:
        ids = _new_entries(own, [image for _record, image in mine])
        targets += [QuPathTarget(record, own, ids[str(image.resolve())]) for record, image in mine]
    return targets


def write_qupath(stack: Placed, sections: Sequence[str]) -> Written:
    """Write the regions, transforms, ontologies and projects of the placed sections among
    *sections* (every one when empty; see the module text). Refused when none is placed, and
    for an atlas whose ontology has several roots."""
    records, skipped = placed_records(stack, sections)
    atlas = atlas_name(stack.workspace.atlas)
    ontology = ontology_record(ontology_of(stack.workspace.atlas), atlas)
    targets = _targets(stack, records)

    def write_entry(target: QuPathTarget) -> tuple[int, Transform | NoTransform]:
        record, folder = target.record, target.folder
        outlines = section_outlines(stack, record, split=False)
        regions = write_roi_set(folder / roi_set_file(atlas), region_rois(outlines))
        frame = section_frame(stack.state, stack.workspace, record)
        transform = section_transform(frame, stack.warp(record))
        path = folder / transform_file(atlas)
        if isinstance(transform, Skipped):
            path.unlink(missing_ok=True)
        else:
            write_json_atomic(str(path), transform.record)
        return regions, transform

    by_id = {target.record.id: target for target in targets}
    cost = outline_cost(stack, [target.record for target in targets])
    outcomes = each_section(
        stack,
        [target.record for target in targets],
        lambda record: write_entry(by_id[record.id]),
        cost,
    )
    done, failed = split([target.record for target in targets], outcomes)
    projects = list(dict.fromkeys(target.project for target in targets))
    files: list[Path] = []
    for project in projects:
        ontology_path = project.parent / ontology_file(atlas)
        write_json_atomic(str(ontology_path), ontology)
        files += [project, ontology_path]
    unmapped: list[Skipped] = []
    errors: dict[str, ErrorUm] = {}
    for record, (_regions, transform) in done:
        folder = by_id[record.id].folder
        files.append(folder / roi_set_file(atlas))
        if isinstance(transform, Skipped):
            unmapped.append(transform)
        else:
            files.append(folder / transform_file(atlas))
        error = transform.error_um
        if error is not None:
            errors[record.id] = error
    regions = sum(count for _record, (count, _transform) in done)
    return Written(
        path=projects[0],
        message=f"{len(done)} sections, {regions} regions, atlas {atlas}",
        files=files,
        sections=[record.id for record, _outcome in done],
        skipped=[*skipped, *failed],
        facts=QuPathFacts(
            projects=projects, atlas=atlas, no_transform=unmapped, warp_error_um=errors
        ),
    )
