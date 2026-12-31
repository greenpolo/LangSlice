"""The job folder's public files: ``registration.json`` and each section's maps.

``docs/reference/file_formats.md`` describes every field. The state files (``stack.json``
and each section's ``section.json``) stay the job's one working source; what is written
here is derived from them, in public units, for scripts and other programs, and is never
read back as input."""

from __future__ import annotations

import csv
import functools
import json
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import langslice
from langslice.core.maps.section_maps import placement_problem, scale_problem, section_frame
from langslice.core.maps.section_maps import section_maps as compute_maps
from langslice.job.exports.placed import AtlasFacts, MapsFacts, Placed, Skipped, Written
from langslice.job.folder.layout import IMAGES_ARE_PARENT, REGISTRATION_FILE, job_folder_for
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame, SectionMaps
    from langslice.core.sections.cells import SectionCells
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord

REGISTRATION_FORMAT_VERSION = 2
COORDS_FILE = "coords.tif"
LABELS_FILE = "labels.tif"
LABELS_FIJI_FILE = "labels_fiji.tif"
LABELS_CSV_FILE = "labels.csv"
RESIDUAL_FILE = "residual.tif"
CELLS_FILE = "cells_ccf.csv"
FLOAT_COMPRESSION = "zlib"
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
class CodeSource:
    """The code that wrote a file: LangSlice's *version*, the git *commit* of its checkout
    (None for an installed package) and whether that checkout had *uncommitted_changes* to
    tracked files (None without a checkout)."""

    version: str
    commit: str | None
    uncommitted_changes: bool | None


@functools.lru_cache(maxsize=1)
def code_source() -> CodeSource:
    """The :class:`CodeSource` of this process, read once."""
    root = Path(langslice.__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no") if commit else None
    return CodeSource(langslice.__version__, commit, None if status is None else bool(status))


@dataclass(frozen=True)
class SectionPlane:
    """Where a section sits: its position along the slicing axis and its cutting angles."""

    position_mm: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class SectionEntry:
    """One section of ``registration.json``; the image fields are None without a placement."""

    id: str
    order: int
    file: str | None
    size: tuple[int, int] | None
    pixel_size_um: float | None
    pixel_to_atlas_um: list[list[float]] | None
    plane: SectionPlane
    rotation_deg: int
    flip: bool
    deformation_record: str | None
    damaged_regions: list[str]
    problem: str | None


@dataclass(frozen=True)
class RegistrationDoc:
    """``registration.json``: the stack's registration in public units."""

    format_version: int
    written_by: str
    source: CodeSource
    atlas: AtlasFacts | None
    plane: str
    image_folder: str
    submitted: bool
    sections: list[SectionEntry]


def section_entry(stack: Placed, record: SectionRecord) -> SectionEntry:
    """One section of ``registration.json``."""
    frame: SectionFrame | None = None
    problem = placement_problem(stack.state, record)
    if problem is None:
        try:
            frame = section_frame(stack.state, stack.workspace, record)
        except (OSError, ValueError) as exc:
            problem = str(exc)
        else:
            problem = scale_problem(frame)
    return SectionEntry(
        id=record.id,
        order=int(record.index_corrected),
        file=None if frame is None else record.id,
        size=None if frame is None else frame.file_size,
        pixel_size_um=None if frame is None else frame.file_um_per_px,
        pixel_to_atlas_um=None if frame is None else frame.pixel_to_atlas_um().tolist(),
        plane=SectionPlane(record.position_mm, record.pitch_deg, record.yaw_deg),
        rotation_deg=int(record.rotation_deg),
        flip=bool(record.flip),
        deformation_record=stack.stored(record),
        damaged_regions=list(record.damaged_regions),
        problem=problem,
    )


def registration_doc(stack: Placed) -> RegistrationDoc:
    """``registration.json`` of *stack* (see the module text)."""
    state, layout = stack.state, stack.job.layout
    try:
        atlas: AtlasFacts | None = AtlasFacts.of(stack.workspace.atlas)
    except (OSError, ValueError, KeyError):
        atlas = None
    images = stack.workspace.image_folder
    return RegistrationDoc(
        format_version=REGISTRATION_FORMAT_VERSION,
        written_by=f"LangSlice {langslice.__version__}",
        source=code_source(),
        atlas=atlas,
        plane=state.plane,
        image_folder=IMAGES_ARE_PARENT if layout.folder == job_folder_for(images) else images,
        submitted=bool(state.submitted),
        sections=[section_entry(stack, record) for record in state.in_order()],
    )


def write_registration(stack: Placed) -> Written:
    """Write ``registration.json`` atomically."""
    path = stack.job.layout.folder / REGISTRATION_FILE
    write_json_atomic(str(path), asdict(registration_doc(stack)))
    sections = [record.id for record in stack.state.in_order()]
    return Written(path=path, files=[path], sections=sections)


def write_float_channels(
    path: Path, planes: np.ndarray, names: Iterable[str], um_per_px: float, info: dict[str, Any]
) -> None:
    """An ImageJ hyperstack of float32 channels in micrometres, *info* as JSON in its Info tag."""
    import tifffile

    data = np.ascontiguousarray(planes, dtype=np.float32)
    ranges: list[float] = []
    for plane in data:
        finite = np.isfinite(plane)
        low, high = (
            (
                float(plane.min(where=finite, initial=np.inf)),
                float(plane.max(where=finite, initial=-np.inf)),
            )
            if finite.any()
            else (0.0, 1.0)
        )
        ranges += [low, high if high > low else low + 1.0]
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        compression=FLOAT_COMPRESSION,
        resolution=(1.0 / um_per_px, 1.0 / um_per_px),
        metadata={
            "axes": "CYX",
            "unit": "um",
            "Labels": list(names),
            "Ranges": tuple(ranges),
            "Info": json.dumps(info),
        },
    )


def write_labels(
    folder: Path, labels: np.ndarray, atlas: object, um_per_px: float, info: dict[str, Any]
) -> list[Path]:
    """Write ``labels.tif``, ``labels_fiji.tif`` (uint16 dense index) and ``labels.csv``."""
    import tifffile

    from langslice.core.atlas.ontology import structure_table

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


@dataclass(frozen=True)
class PlacedCells:
    """One channel's cells of one section, placed in the atlas."""

    cells: SectionCells
    atlas_um: np.ndarray
    region_ids: np.ndarray


def _cell_row(held: PlacedCells, index: int, table: dict[int, dict[str, Any]]) -> list[object]:
    """One cell's row of ``cells_ccf.csv``."""
    uid = int(held.region_ids[index])
    um = ("" if not np.isfinite(v) else round(float(v), 2) for v in held.atlas_um[index])
    return [
        held.cells.channel.name,
        held.cells.channel.marker or "",
        int(held.cells.rows[index]),
        round(float(held.cells.xy_px[index, 0]), 3),
        round(float(held.cells.xy_px[index, 1]), 3),
        *um,
        uid,
        str(table.get(uid, {}).get("acronym", "")) if uid else "",
    ]


def write_cells(folder: Path, placed: Sequence[PlacedCells], atlas: object) -> list[Path]:
    """Write ``cells_ccf.csv`` of one section, or remove an earlier one when it has no cells now."""
    from langslice.core.atlas.ontology import structure_table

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
            writer.writerows(_cell_row(held, index, table) for index in range(held.cells.count))
    return [path]


def write_section_maps(
    folder: Path, maps: SectionMaps, atlas: object, deformation_record: str | None
) -> list[Path]:
    """Write one section's maps in *folder*, removing a stale residual."""
    folder.mkdir(parents=True, exist_ok=True)
    info = {
        "section": maps.section_id,
        "grid_size": list(maps.grid_size),
        "full_resolution": maps.full_resolution,
        "um_per_px": maps.um_per_px,
        "pixel_to_atlas_um": maps.pixel_to_atlas_um.tolist(),
        "written_by": f"LangSlice {langslice.__version__}",
    }
    write_float_channels(
        folder / COORDS_FILE,
        np.moveaxis(maps.coords, -1, 0),
        ("axis0_um", "axis1_um", "axis2_um"),
        maps.um_per_px,
        {**info, "content": "atlas micrometres per pixel, NaN outside the atlas"},
    )
    labels_info = {**info, "content": "atlas ids per pixel, 0 outside the atlas"}
    labels = write_labels(folder, maps.labels, atlas, maps.um_per_px, labels_info)
    residual_path = folder / RESIDUAL_FILE
    if maps.residual is None:
        residual_path.unlink(missing_ok=True)
        return [folder / COORDS_FILE, *labels]
    write_float_channels(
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
    return [folder / COORDS_FILE, *labels, residual_path]


def placed_cells(
    stack: Placed, record: SectionRecord, frame: SectionFrame, warp: DeformableRecord | None
) -> tuple[list[PlacedCells], list[Skipped]]:
    """Each cell channel's cells placed in the atlas, and each channel left unread."""
    from langslice.core.geometry.transforms import AffineTransform
    from langslice.core.sections.cells import section_cells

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


def section_maps(
    stack: Placed, record: SectionRecord, *, full_resolution: bool = False
) -> SectionMaps:
    """One section's maps as :func:`write_maps` writes them, in memory and written nowhere.

    ``ValueError`` saying why for a section without a placement, or whose applied record or
    image file cannot be read.
    """
    problem = placement_problem(stack.state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    frame = section_frame(stack.state, stack.workspace, record)
    return compute_maps(stack.workspace, frame, stack.warp(record), full_resolution=full_resolution)


def _write_section(
    stack: Placed, record: SectionRecord, full_resolution: bool
) -> tuple[list[Path], list[Skipped]]:
    """Compute and write one section's maps and cells; the files and the cell channels left
    out."""
    workspace = stack.workspace
    folder = stack.job.layout.section_dir(record.id)
    frame = section_frame(stack.state, workspace, record)
    warp = stack.warp(record)
    maps = compute_maps(workspace, frame, warp, full_resolution=full_resolution)
    cells, cells_skipped = placed_cells(stack, record, frame, warp)
    try:
        files = write_cells(folder, cells, workspace.atlas)
    except OSError as exc:
        files = []
        cells_skipped.append(Skipped(record.id, str(exc)))
    files += write_section_maps(folder, maps, workspace.atlas, stack.stored(record))
    return files, cells_skipped


def write_maps(stack: Placed, sections: Sequence[str], full_resolution: bool) -> Written:
    """Write each placed section's maps of *sections* (every one when empty) into its section
    folder, one after another. A section without a placement, or whose files cannot be read or
    written, is skipped with its reason; ``stack.progress`` hears of each placed section."""
    chosen = set(sections)
    records = [record for record in stack.state.in_order() if not chosen or record.id in chosen]
    problems = {record.id: placement_problem(stack.state, record) for record in records}
    ready = [record for record in records if problems[record.id] is None]
    skipped = [Skipped(sid, problem) for sid, problem in problems.items() if problem is not None]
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
