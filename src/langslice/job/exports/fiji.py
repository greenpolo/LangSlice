"""A job's atlas regions as ImageJ ROI sets, one per section, for Fiji's ROI Manager.

``exports/fiji/<name>.zip`` (``<name>`` as for ``sections/<name>/``) holds the section's
regions as the QuPath export traces them (:mod:`langslice.job.exports.region_outlines`), on
the pixels of its image file at full resolution. Each region of each hemisphere is one ROI
named ``Left: <acronym>`` or ``Right: <acronym>``, outlined in the atlas colour, listed after
the region above it (``root`` first) so a region and its subregions are both there to measure.
A region in one piece without holes is a polygon ROI; any other is a composite ROI of its
pieces and holes. Each ROI carries the properties ``id``, ``parent_id``, ``acronym``, ``name``
and ``hemisphere``.

In Fiji, open the section's image file, then drag the .zip onto Fiji (or ROI Manager > More >
Open).
"""

from __future__ import annotations

import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from roifile import ROI_OPTIONS, ROI_TYPE, ImagejRoi

from langslice.core.maps.section_maps import placement_problem
from langslice.job.exports.exporter import ExportGroup, Placed, Written, nothing_placed
from langslice.job.exports.region_outlines import (
    Polygon,
    RegionOutline,
    SectionOutlines,
    outline_sections,
)
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord

FIJI_FOLDER = "fiji"
PATH_MOVE, PATH_LINE, PATH_CLOSE = 0.0, 1.0, 4.0


def _colour(rgb: tuple[int, int, int]) -> bytes:
    """An opaque ImageJ colour (ARGB, the file's byte order)."""
    return bytes((255, *rgb))


def _path(polygons: list[Polygon]) -> np.ndarray:
    """*polygons* as an ImageJ composite ROI's path: move, lines and close per ring."""
    steps: list[float] = []
    for polygon in polygons:
        for ring in polygon:
            first, *rest = ring[:-1]
            steps += [PATH_MOVE, *first]
            for point in rest:
                steps += [PATH_LINE, *point]
            steps.append(PATH_CLOSE)
    return np.asarray(steps, dtype=np.float32)


def region_roi(region: RegionOutline) -> ImagejRoi:
    """One region as an ImageJ ROI in its file's pixels (see the module text)."""
    if len(region.polygons) == 1 and len(region.polygons[0]) == 1:
        roi = ImagejRoi.frompoints(np.asarray(region.polygons[0][0][:-1]), name=region.label)
        roi.roitype = ROI_TYPE.POLYGON
        roi.options = ROI_OPTIONS.SUB_PIXEL_RESOLUTION
    else:
        roi = ImagejRoi(name=region.label)
        roi.roitype = ROI_TYPE.RECT
        roi.multi_coordinates = _path(region.polygons)
        roi.shape_roi_size = len(roi.multi_coordinates)
        points = np.asarray(
            [point for polygon in region.polygons for ring in polygon for point in ring]
        )
        low, high = np.floor(points.min(axis=0)), np.ceil(points.max(axis=0))
        roi.left, roi.top = int(low[0]), int(low[1])
        roi.right, roi.bottom = int(high[0]), int(high[1])
    roi.stroke_color = _colour(region.colour)
    roi.props = "".join(
        f"{key}: {value}\n"
        for key, value in (
            ("id", region.region_id),
            ("parent_id", region.parent_id),
            ("acronym", region.acronym),
            ("name", region.name),
            ("hemisphere", region.side),
        )
    )
    return roi


def write_roi_set(path: Path, regions: list[RegionOutline]) -> int:
    """Write *regions* as one ImageJ ROI set; how many ROIs it holds. Each entry is named
    ``<label>.roi``: the ROI Manager lists a ROI by its entry's name (an acronym's ``/``, as
    in ``ACAd2/3``, stays: ImageJ reads the entry name whole)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        atomic_file(path, "wb") as handle,
        zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as archive,
    ):
        for region in regions:
            archive.writestr(f"{region.label}.roi", region_roi(region).tobytes())
    return len(regions)


@dataclass(frozen=True)
class Fiji:
    """Each placed section's atlas regions as an ImageJ ROI set (see the module text).

    Attributes
    ----------
    sections
        The ids of the sections written (every placed section when empty).
    """

    name: str = "fiji"
    label: str = "Fiji ROI sets (.zip)"
    about: str = (
        "Opens in Fiji: open a section's image, then drag its .zip onto Fiji for its atlas "
        "regions as ROIs."
    )
    group: ExportGroup | None = ExportGroup.ANALYSE
    slow: str = ""
    sections: tuple[str, ...] = ()

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the ROI sets (``PRECONDITION`` when no section is placed)."""
        started = time.perf_counter()
        folder = out / FIJI_FOLDER
        chosen = set(self.sections)
        skipped: list[dict[str, str]] = []
        records: list[SectionRecord] = []
        for record in placed.state.in_order():
            if chosen and record.id not in chosen:
                continue
            problem = placement_problem(placed.state, record)
            if problem is not None:
                skipped.append({"id": record.id, "reason": problem})
                continue
            records.append(record)
        if not records:
            raise nothing_placed(skipped)
        layout = placed.job.layout
        if not placed.persist:
            return Written(
                path=str(folder),
                files=[
                    (str(folder / f"{layout.section_name(record.id)}.zip"), "fiji_rois")
                    for record in records
                ],
                sections=[record.id for record in records],
                skipped=skipped,
                written=False,
            )
        files: list[tuple[str, str]] = []
        written: list[str] = []
        images: dict[str, str] = {}
        regions = 0

        def write_set(record: SectionRecord, outlines: SectionOutlines) -> tuple[Path, int]:
            path = folder / f"{layout.section_name(record.id)}.zip"
            return path, write_roi_set(path, outlines.walk())

        for record, outcome in zip(
            records, outline_sections(placed, records, write_set), strict=True
        ):
            if outcome.value is None:
                skipped.append({"id": record.id, "reason": outcome.reason})
                continue
            path, count = outcome.value
            regions += count
            files.append((str(path), "fiji_rois"))
            images[str(path)] = str(Path(placed.workspace.image_path(record.id)))
            written.append(record.id)
        return Written(
            path=str(folder),
            message=f"{len(written)} sections, {regions} regions",
            files=files,
            sections=written,
            skipped=skipped,
            seconds=time.perf_counter() - started,
            facts={"images": images},
        )
