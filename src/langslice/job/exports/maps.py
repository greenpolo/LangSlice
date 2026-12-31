"""Each section's maps: the atlas point, region and residual of every pixel, in memory and as
the files of ``sections/<name>/`` (``docs/reference/file_formats.md``)."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import tifffile

import langslice
from langslice.core.atlas.ontology import structure_table
from langslice.core.atlas.planes import left_of_voxels
from langslice.core.geometry.bands import in_bands
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.sections.cells import section_cells
from langslice.job.exports.placed import MapsFacts, Placed, Skipped, Written, placed_records
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.sections.cells import SectionCells
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.core.workspace import Workspace

COORDS_FILE = "coords.tif"
LABELS_FILE = "labels.tif"
LABELS_FIJI_FILE = "labels_fiji.tif"
LABELS_CSV_FILE = "labels.csv"
RESIDUAL_FILE = "residual.tif"
CELLS_FILE = "cells_ccf.csv"
CELLS_COLUMNS = (
    "channel",
    "marker",
    "cell",
    "x_px",
    "y_px",
    "axis0_um",
    "axis1_um",
    "axis2_um",
    "region_id",
    "acronym",
)


@dataclass(frozen=True)
class MapTiles:
    """The tiles the maps are computed in, a band of rows per thread: at most ``pixels`` a tile
    (its arrays stay in cache) and ``columns`` wide (the 3x3 products of a row stay below the
    size the linear algebra library threads itself, which many callers at once do not survive)."""

    pixels: int = 1 << 16
    columns: int = 1 << 13


MAP_TILES = MapTiles()


@dataclass(frozen=True)
class SectionMaps:
    """One section's maps on the file resized to ``grid_size`` ``(width, height)``: ``coords``
    ``(rows, cols, 3)`` float32 atlas micrometres (NaN outside the atlas), ``labels`` uint32
    atlas ids (0 there), ``residual`` ``(rows, cols, 2)`` float32 ``(d_row, d_col)`` grid pixels
    (None without a deformation): ``coords = pixel_to_atlas_um @ [row + d_row, col + d_col, 1]``."""

    section_id: str
    grid_size: tuple[int, int]
    full_resolution: bool
    um_per_px: float
    pixel_to_atlas_um: np.ndarray
    coords: np.ndarray
    labels: np.ndarray
    residual: np.ndarray | None


@dataclass(frozen=True)
class SectionLabels:
    """One section's ``labels`` (uint32 atlas ids) and ``left`` (the animal's left hemisphere)
    on the file resized to ``grid_size``, as :class:`SectionMaps` places them."""

    section_id: str
    grid_size: tuple[int, int]
    um_per_px: float
    labels: np.ndarray
    left: np.ndarray


def tile_boxes(
    width: int, height: int, rows: slice | None = None
) -> list[tuple[int, int, int, int]]:
    """``(r0, r1, c0, c1)`` of every tile of a *width* by *height* grid (of its band *rows*),
    covering each pixel once."""
    start, stop = (0, height) if rows is None else (rows.start, rows.stop)
    columns = max(1, min(width, MAP_TILES.columns, MAP_TILES.pixels))
    step = max(1, MAP_TILES.pixels // columns)
    return [
        (r0, min(stop, r0 + step), c0, min(width, c0 + columns))
        for r0 in range(start, stop, step)
        for c0 in range(0, width, columns)
    ]


def fill_tiles(fill: Callable[[tuple[int, int, int, int]], None], width: int, height: int) -> None:
    """*fill* on every tile of a *width* by *height* grid, a band of rows per thread."""

    def band(rows: slice) -> None:
        for box in tile_boxes(width, height, rows):
            fill(box)

    in_bands(band, (height, width))


class GridSampler:
    """A section's grid of *size* ``(width, height)`` moved tile by tile to native atlas-plane
    pixels, through *warp* when given."""

    def __init__(self, frame: SectionFrame, warp: DeformableRecord | None, size: tuple[int, int]):
        width, height = int(size[0]), int(size[1])
        self.grid = frame.grid((width, height))
        self.to_native = frame.to_native(warp, with_inverse=False) @ AffineTransform(
            self.grid.affine
        )
        self.cols = np.arange(width, dtype=np.float64)
        self.rows = np.arange(height, dtype=np.float64)

    def native(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """Native atlas-plane points ``(r1 - r0, c1 - c0, 2)`` of the tile ``[r0:r1, c0:c1]``."""
        return self.to_native.transform_points(self.grid.index_grid(r0, r1)[:, c0:c1])


def section_labels(
    workspace: Workspace,
    frame: SectionFrame,
    warp: DeformableRecord | None,
    *,
    size: tuple[int, int] | None = None,
) -> SectionLabels:
    """The section's labels and hemispheres on its working copy, or on the file resized to
    *size* ``(width, height)``, without holding its coordinates."""
    width, height = (int(n) for n in (size or frame.working_size))
    sampler = GridSampler(frame, warp, (width, height))
    resolution = np.asarray(frame.atlas.resolution_um, dtype=np.float64)
    labels = np.empty((height, width), dtype=np.uint32)
    left = np.zeros((height, width), dtype=bool)

    def fill(box: tuple[int, int, int, int]) -> None:
        r0, r1, c0, c1 = box
        um, ids = frame.place(sampler.native(r0, r1, c0, c1))
        labels[r0:r1, c0:c1] = ids
        inside = ids > 0
        if inside.any():
            points = um[inside].astype(np.float32)
            voxels = np.divide(points, resolution, dtype=np.float64).T
            left[r0:r1, c0:c1][inside] = left_of_voxels(workspace.atlas, voxels)

    fill_tiles(fill, width, height)
    return SectionLabels(
        frame.section_id, (width, height), frame.grid_um_per_px((width, height)), labels, left
    )


def section_maps(
    frame: SectionFrame, warp: DeformableRecord | None, *, full_resolution: bool = False
) -> SectionMaps:
    """The section's maps on its working copy, or with *full_resolution* on the file's pixels."""
    width, height = frame.file_size if full_resolution else frame.working_size
    sampler = GridSampler(frame, warp, (width, height))
    back = (
        None
        if warp is None
        else (frame.to_native() @ AffineTransform(sampler.grid.affine)).inverse()
    )
    coords = np.empty((height, width, 3), dtype=np.float32)
    labels = np.empty((height, width), dtype=np.uint32)
    residual = None if back is None else np.empty((height, width, 2), dtype=np.float32)

    def fill(box: tuple[int, int, int, int]) -> None:
        r0, r1, c0, c1 = box
        native = sampler.native(r0, r1, c0, c1)
        coords[r0:r1, c0:c1], labels[r0:r1, c0:c1] = frame.place(native)
        if residual is not None and back is not None:
            moved = back.transform_points(native)
            moved[..., 0] -= sampler.cols[None, c0:c1]
            moved[..., 1] -= sampler.rows[r0:r1, None]
            residual[r0:r1, c0:c1] = moved[..., ::-1].astype(np.float32)

    fill_tiles(fill, width, height)
    return SectionMaps(
        section_id=frame.section_id,
        grid_size=(width, height),
        full_resolution=full_resolution,
        um_per_px=frame.grid_um_per_px((width, height)),
        pixel_to_atlas_um=frame.pixel_to_atlas_um((width, height)),
        coords=coords,
        labels=labels,
        residual=residual,
    )


def placed_maps(stack: Placed, record: SectionRecord, *, full_resolution: bool) -> SectionMaps:
    """One section's maps as :func:`write_maps` writes them; ``ValueError`` for a section
    without a placement or whose record or file cannot be read."""
    problem = placement_problem(stack.state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    frame = section_frame(stack.state, stack.workspace, record)
    return section_maps(frame, stack.warp(record), full_resolution=full_resolution)


def _float_channels(
    path: Path, planes: np.ndarray, names: Iterable[str], um_per_px: float, info: dict[str, Any]
) -> None:
    """An ImageJ hyperstack of float32 channels in micrometres, *info* as JSON in its Info."""
    data = np.ascontiguousarray(planes, dtype=np.float32)
    ranges: list[float] = []
    for plane in data:
        finite = np.isfinite(plane)
        low = float(plane.min(where=finite, initial=np.inf)) if finite.any() else 0.0
        high = float(plane.max(where=finite, initial=-np.inf)) if finite.any() else 1.0
        ranges += [low, high if high > low else low + 1.0]
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        compression="zlib",
        resolution=(1.0 / um_per_px, 1.0 / um_per_px),
        metadata={
            "axes": "CYX",
            "unit": "um",
            "Labels": list(names),
            "Ranges": tuple(ranges),
            "Info": json.dumps(info),
        },
    )


def _labels(
    folder: Path, labels: np.ndarray, atlas: BrainAtlas, um_per_px: float, info: dict[str, Any]
) -> list[Path]:
    """``labels.tif``, ``labels_fiji.tif`` (each id's place, with the atlas colours) and
    ``labels.csv`` (each place's id)."""
    ids = np.unique(labels)
    ids = ids[ids != 0]
    if ids.size > 65535:
        raise ValueError("More than 65535 regions in one section")
    dense = np.zeros(labels.shape, dtype=np.uint16)
    if ids.size:
        dense = (np.searchsorted(ids, labels) + 1).astype(np.uint16)
        dense[labels == 0] = 0
    rows = structure_table(atlas)
    table: list[tuple[int, int, str, str, int, int, int]] = []
    for index, uid in enumerate(int(v) for v in ids):
        entry = rows.get(uid, {})
        rgb = entry.get("rgb_triplet") or (255, 255, 255)
        acronym, name = str(entry.get("acronym", uid)), str(entry.get("name", uid))
        table.append((index + 1, uid, acronym, name, int(rgb[0]), int(rgb[1]), int(rgb[2])))
    tifffile.imwrite(
        folder / LABELS_FILE,
        labels.astype(np.uint32),
        compression="zlib",
        predictor=True,
        description=json.dumps(info),
    )
    lut = np.zeros((3, 256), dtype=np.uint8)
    for index, _uid, _acronym, _name, red, green, blue in table[:255]:
        lut[:, index] = (red, green, blue)
    tifffile.imwrite(
        folder / LABELS_FIJI_FILE,
        dense,
        imagej=True,
        compression="zlib",
        resolution=(1.0 / um_per_px, 1.0 / um_per_px),
        metadata={
            "axes": "YX",
            "unit": "um",
            "mode": "color",
            "LUTs": [lut],
            "Ranges": (0.0, 255.0),
            "Info": json.dumps({**info, "index": "labels.csv: index -> atlas id"}),
        },
    )
    with (folder / LABELS_CSV_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "id", "acronym", "name", "r", "g", "b"])
        writer.writerows(table)
    return [folder / LABELS_FILE, folder / LABELS_FIJI_FILE, folder / LABELS_CSV_FILE]


def _maps_files(
    folder: Path, maps: SectionMaps, atlas: BrainAtlas, deformation_record: str | None
) -> list[Path]:
    """One section's map files in *folder*, removing a residual no longer there."""
    folder.mkdir(parents=True, exist_ok=True)
    info = {
        "section": maps.section_id,
        "grid_size": list(maps.grid_size),
        "full_resolution": maps.full_resolution,
        "um_per_px": maps.um_per_px,
        "pixel_to_atlas_um": maps.pixel_to_atlas_um.tolist(),
        "written_by": f"LangSlice {langslice.__version__}",
    }
    _float_channels(
        folder / COORDS_FILE,
        np.moveaxis(maps.coords, -1, 0),
        ("axis0_um", "axis1_um", "axis2_um"),
        maps.um_per_px,
        {**info, "content": "atlas micrometres per pixel, NaN outside the atlas"},
    )
    labels_info = {**info, "content": "atlas ids per pixel, 0 outside the atlas"}
    labels = _labels(folder, maps.labels, atlas, maps.um_per_px, labels_info)
    files = [folder / COORDS_FILE, *labels]
    residual_path = folder / RESIDUAL_FILE
    if maps.residual is None:
        residual_path.unlink(missing_ok=True)
        return files
    _float_channels(
        residual_path,
        np.moveaxis(maps.residual, -1, 0),
        ("d_row_px", "d_col_px"),
        maps.um_per_px,
        {
            **info,
            "content": "displacement (drow, dcol) in grid pixels: "
            "atlas_um = pixel_to_atlas_um @ [row + drow, col + dcol, 1]",
            "deformation_record": deformation_record,
        },
    )
    return [*files, residual_path]


@dataclass(frozen=True)
class PlacedCells:
    """One channel's cells of one section and each one's atlas point and region."""

    cells: SectionCells
    atlas_um: np.ndarray
    region_ids: np.ndarray


def _placed_cells(
    stack: Placed, record: SectionRecord, frame: SectionFrame, warp: DeformableRecord | None
) -> tuple[list[PlacedCells], list[Skipped]]:
    """Each cell channel's cells placed in the atlas, and each channel left unread."""
    ids = [section.id for section in stack.state.slices]
    out: list[PlacedCells] = []
    unread: list[Skipped] = []
    for channel in stack.workspace.settings.cell_channels:
        try:
            cells = section_cells(stack.workspace, channel, record.id, ids)
        except (OSError, ValueError, KeyError) as exc:
            unread.append(Skipped(record.id, f"{channel.name}: {exc}"))
            continue
        if cells is None:
            continue
        to_native = frame.to_native(warp, with_inverse=False) @ AffineTransform(frame.grid().affine)
        um, regions = frame.place(to_native.transform_points(cells.xy_px[:, :2]))
        out.append(PlacedCells(cells, um, regions))
    return out, unread


def _cells_file(folder: Path, placed: Sequence[PlacedCells], atlas: BrainAtlas) -> list[Path]:
    """``cells_ccf.csv`` of one section, or none (an earlier one removed) without cells."""
    path = folder / CELLS_FILE
    if not placed:
        path.unlink(missing_ok=True)
        return []
    folder.mkdir(parents=True, exist_ok=True)
    table = structure_table(atlas)
    with atomic_file(path, "w") as text:
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(CELLS_COLUMNS)
        for held in placed:
            for index in range(held.cells.count):
                uid = int(held.region_ids[index])
                um = (round(float(v), 2) if np.isfinite(v) else "" for v in held.atlas_um[index])
                writer.writerow(
                    [
                        held.cells.channel.name,
                        held.cells.channel.marker or "",
                        int(held.cells.rows[index]),
                        round(float(held.cells.xy_px[index, 0]), 3),
                        round(float(held.cells.xy_px[index, 1]), 3),
                        *um,
                        uid,
                        str(table.get(uid, {}).get("acronym", "")) if uid else "",
                    ]
                )
    return [path]


def _write_section(
    stack: Placed, record: SectionRecord, full_resolution: bool
) -> tuple[list[Path], list[Skipped]]:
    """One section's maps and cells written; the files and the cell channels left out."""
    workspace = stack.workspace
    folder = stack.job.layout.section_dir(record.id)
    frame = section_frame(stack.state, workspace, record)
    warp = stack.warp(record)
    maps = section_maps(frame, warp, full_resolution=full_resolution)
    cells, cells_skipped = _placed_cells(stack, record, frame, warp)
    try:
        files = _cells_file(folder, cells, workspace.atlas)
    except OSError as exc:
        files = []
        cells_skipped.append(Skipped(record.id, str(exc)))
    files += _maps_files(folder, maps, workspace.atlas, stack.stored(record))
    return files, cells_skipped


def write_maps(stack: Placed, sections: Sequence[str], full_resolution: bool) -> Written:
    """Write the maps of the placed sections among *sections* (every one when empty) into
    their section folders, one after another; a section that cannot be written is skipped."""
    ready, skipped = placed_records(stack, sections, refuse=False)
    files: list[Path] = []
    done: list[str] = []
    cells_skipped: list[Skipped] = []
    stack.progress(0, len(ready))
    for count, record in enumerate(ready, start=1):
        try:
            written, unplaced = _write_section(stack, record, full_resolution)
        except (OSError, ValueError) as exc:
            skipped.append(Skipped(record.id, str(exc)))
        else:
            files += written
            cells_skipped += unplaced
            done.append(record.id)
        stack.progress(count, len(ready))
    return Written(
        path=stack.job.layout.sections_dir,
        message=f"{len(done)} sections",
        files=files,
        sections=done,
        skipped=skipped,
        facts=MapsFacts(full_resolution=full_resolution, cells_skipped=cells_skipped),
    )
