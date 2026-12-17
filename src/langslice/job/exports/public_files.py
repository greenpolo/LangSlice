"""The job folder's public files: ``registration.json`` and each section's maps.

``docs/reference/file_formats.md`` describes every field. ``state.json`` stays the
job's one working source; what is written here is derived from it, in
public units, for scripts and other programs, and is never read back as
input:"""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import logging
import subprocess
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import langslice
from langslice.core.jsonable import to_jsonable
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.maps.section_maps import section_maps as compute_maps
from langslice.core.refusal import RefusalCode
from langslice.core.stack.record_store import applied
from langslice.job import library_copy
from langslice.job.exports.exporter import ExportGroup, Placed, Written
from langslice.job.exports.quint import QUICKNII_FILE, VISUALIGN_FILE
from langslice.job.folder.layout import (
    IMAGES_ARE_PARENT,
    REGISTRATION_FILE,
    JobLayout,
    job_folder_for,
)
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame, SectionMaps
    from langslice.core.sections.cells import SectionCells
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)

REGISTRATION_FORMAT_VERSION = 1
MAPS_FORMAT_VERSION = 1
COORDS_FILE = "coords.tif"
LABELS_FILE = "labels.tif"
LABELS_FIJI_FILE = "labels_fiji.tif"
LABELS_CSV_FILE = "labels.csv"
RESIDUAL_FILE = "residual.tif"
MAPS_FILE = "maps.json"
CELLS_FILE = "cells_ccf.csv"
LINE_END = "\n"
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
    "fitted_on",
)
SECTION_FILES: dict[str, str] = {
    "coords": COORDS_FILE,
    "labels": LABELS_FILE,
    "labels_fiji": LABELS_FIJI_FILE,
    "labels_csv": LABELS_CSV_FILE,
    "residual": RESIDUAL_FILE,
    "cells": CELLS_FILE,
    "maps": MAPS_FILE,
}
CONVENTION = (
    "Atlas coordinates are BrainGlobe micrometres in the atlas's own axis order "
    "(atlas.orientation; packaged atlases are 'asr': axis 0 anterior to posterior, "
    "1 superior to inferior, 2 right to left), voxel i's centre at i * resolution_um. "
    "Image pixels are [row, col] of the image FILE as stored (no rotation or flip "
    "applied; those are in the mapping), pixel centres at integers, row 0 at the top. "
    "pixel_to_atlas_um maps [row, col, 1] to atlas micrometres under the linear "
    "placement; with a deformation, the maps export_maps writes hold the complete "
    "mapping: coords.tif, and residual.tif the displacement d such that atlas_um = "
    "pixel_to_atlas_um @ [row + d_row, col + d_col, 1] on that grid (a section's "
    "maps entry is null until they are written)."
)
NOTE = (
    "Derived from state.json on every change and never read back: edit nothing "
    "here. Change a registration through the tools (langslice.open_job in Python, "
    "or a registration agent's MCP tools). Edited maps or label images become a "
    "registration only through a fit (see docs/reference/file_formats.md)."
)


@functools.lru_cache(maxsize=1)
def source() -> dict[str, Any]:
    """The git commit of the LangSlice checkout in use and whether it had uncommitted changes."""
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
    return {
        "version": langslice.__version__,
        "commit": commit,
        "uncommitted_changes": bool(status) if status is not None else None,
    }


def digest(value: Any) -> str:
    """SHA-256 of a JSON value (sorted keys)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def parameters(
    state: Stack,
    record: SectionRecord,
    atlas: dict[str, Any] | None,
) -> dict[str, Any]:
    """The section's registration parameters in public units, as ``state.json`` holds them."""
    transform = record.transform
    held = applied(state, record)
    deformation: dict[str, Any] | None
    if held is None:
        deformation = None
    else:
        deformation = {
            "kind": "residual",
            "record": held.record,
            "key": held.key,
            "steps": to_jsonable(held.steps),
            "inverse_source": held.inverse_source,
        }
    position = record.position_mm
    affine: dict[str, Any] | None = None
    if transform is not None:
        physical = None
        if transform.physical is not None:
            physical = transform.physical.to_json()
        affine = {
            "kind": transform.kind,
            "params": list(transform.params),
            "params_convention": (
                "normalized 2x3 [a, b, tx, c, d, ty] on the oriented section render: "
                "x as a fraction of its width, y of its height (langslice.core.geometry.affine)"
            ),
            "physical": physical,
            "mirrored": bool(transform.mirrored),
        }
    return {
        "atlas": None
        if atlas is None
        else {"name": atlas.get("name"), "version": atlas.get("version")},
        "plane": {
            "name": state.plane,
            "position_mm": position,
            "position_um": position * 1000.0,
            "position_source": record.position_source,
            "pitch_deg": record.pitch_deg,
            "yaw_deg": record.yaw_deg,
        },
        "orientation": {
            "rotation_deg": int(record.rotation_deg),
            "flip": bool(record.flip),
            "order": "rotate (counter-clockwise quarter turns) first, then flip left-right",
        },
        "affine": affine,
        "deformation": deformation,
        "damaged": bool(record.damaged),
        "damaged_regions": list(record.damaged_regions),
    }


def section_entry(
    state: Stack,
    workspace: Workspace | None,
    layout: JobLayout,
    record: SectionRecord,
    atlas: dict[str, Any] | None,
) -> dict[str, Any]:
    """One section of ``registration.json``."""
    from langslice.core.maps.section_maps import (
        placement_problem,
        scale_problem,
        section_frame,
    )

    folder = layout.section_dir(record.id)
    entry: dict[str, Any] = {
        "id": record.id,
        "order": int(record.index_corrected),
        "folder": layout.relative(folder),
        "parameters": parameters(state, record, atlas),
    }
    frame: SectionFrame | None = None
    problem = placement_problem(state, record)
    if problem is None and workspace is None:
        problem = "not computed (no workspace)"
    if problem is None:
        assert workspace is not None
        try:
            frame = section_frame(state, workspace, record)
        except Exception as exc:
            logger.warning("No frame for %s", record.id, exc_info=True)
            problem = str(exc)
        else:
            problem = scale_problem(frame)
    entry["image"] = (
        None
        if frame is None
        else {
            "file": record.id,
            "size": list(frame.file_size),
            "pixel_size_um": frame.file_um_per_px,
            "pixel_size_source": frame.calibration_source,
        }
    )
    entry["pixel_to_atlas_um"] = None if frame is None else frame.pixel_to_atlas_um().tolist()
    entry["mapping"] = None
    if frame is not None:
        entry["mapping"] = (
            "linear" if record.transform else "linear (identity in-plane: no transform written)"
        )
    if (
        frame is not None
        and entry["parameters"]["deformation"] is not None
        and entry["parameters"]["deformation"]["kind"] == "residual"
    ):
        entry["mapping"] = "linear + residual"
    entry["problem"] = problem
    entry["parameters_digest"] = digest(
        {
            "parameters": entry["parameters"],
            "matrix": entry["pixel_to_atlas_um"],
            "image": entry["image"],
        }
    )
    entry["maps"] = maps_status(layout, record.id, entry["parameters_digest"])
    return entry


def maps_status(layout: JobLayout, section_id: str, current: str) -> dict[str, Any] | None:
    """The section's written maps (``maps.json``) and whether they are current."""
    folder = layout.section_dir(section_id)
    try:
        held = json.loads((folder / MAPS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    files = {
        kind: layout.relative(folder / name)
        for kind, name in SECTION_FILES.items()
        if (folder / name).exists()
    }
    return {
        "files": files,
        "grid_size": held.get("grid_size"),
        "full_resolution": held.get("full_resolution"),
        "pixel_to_atlas_um": held.get("pixel_to_atlas_um"),
        "current": held.get("parameters_digest") == current,
    }


def registration_document(
    state: Stack,
    workspace: Workspace | None,
    layout: JobLayout,
) -> dict[str, Any]:
    """``registration.json`` for *state* (see the module text)."""
    atlas: dict[str, Any] | None = None
    if workspace is not None:
        try:
            from langslice.core.pictures.layers import atlas_facts

            atlas = atlas_facts(workspace.atlas)
        except Exception:
            logger.warning("registration.json: the atlas could not be read", exc_info=True)
    exports = {
        kind: layout.relative(layout.exports_dir / name)
        for kind, name in (("quicknii", QUICKNII_FILE), ("visualign", VISUALIGN_FILE))
        if (layout.exports_dir / name).exists()
    }
    return {
        "format_version": REGISTRATION_FORMAT_VERSION,
        "written_by": f"LangSlice {langslice.__version__}",
        "source": {**source(), **library_copy.provenance(layout.folder)},
        "note": NOTE,
        "convention": CONVENTION,
        "atlas": atlas if atlas is not None else {"name": state.atlas},
        "plane": state.plane,
        "cutting_angles_deg": (
            None
            if state.mixed_angles
            else dict(zip(("pitch", "yaw"), state.stack_angles, strict=True))
        ),
        "image_folder": _image_folder(
            layout, workspace.image_folder if workspace is not None else state.image_folder
        ),
        "submitted": bool(state.submitted),
        "sections": [
            section_entry(state, workspace, layout, record, atlas) for record in state.in_order()
        ],
        "exports": exports,
    }


def _image_folder(layout: JobLayout, images: str) -> str:
    """The image folder as ``job.json`` stores it: relative to the job folder's parent."""
    if layout.folder == job_folder_for(images):
        return IMAGES_ARE_PARENT
    return str(images)


def write_registration(
    layout: JobLayout,
    state: Stack,
    workspace: Workspace | None,
) -> Path | None:
    """Write ``registration.json`` atomically; never raises (None on failure)."""
    path = layout.folder / REGISTRATION_FILE
    try:
        write_json_atomic(str(path), registration_document(state, workspace, layout))
    except Exception:
        logger.warning("Could not write %s", path, exc_info=True)
        return None
    return path


FLOAT_COMPRESSION = "zlib"


def _imagej_resolution(um_per_px: float) -> dict[str, Any]:
    return {"resolution": (1.0 / um_per_px, 1.0 / um_per_px)}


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
        **_imagej_resolution(um_per_px),
        metadata={
            "axes": "CYX",
            "unit": "um",
            "Labels": list(names),
            "Ranges": tuple(ranges),
            "Info": json.dumps(info),
        },
    )


def write_labels(
    folder: Path, labels: np.ndarray, atlas: Any, um_per_px: float, info: dict[str, Any]
) -> list[tuple[Path, str]]:
    """Write ``labels.tif``, ``labels_fiji.tif`` (uint16 dense index) and ``labels.csv``."""
    import tifffile

    from langslice.core.atlas.tree import structure_table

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
        table.append(
            (
                index + 1,
                uid,
                str(entry.get("acronym", uid)),
                str(entry.get("name", uid)),
                int(rgb[0]),
                int(rgb[1]),
                int(rgb[2]),
            )
        )
    tifffile.imwrite(
        folder / LABELS_FILE,
        labels.astype(np.uint32),
        compression="zlib",
        predictor=True,
        description=json.dumps(info),
    )
    lut = np.zeros((3, 256), dtype=np.uint8)
    for index, _uid, _acronym, _name, red, green, blue in table:
        if index < 256:
            lut[:, index] = (red, green, blue)
    tifffile.imwrite(
        folder / LABELS_FIJI_FILE,
        dense,
        imagej=True,
        compression="zlib",
        **_imagej_resolution(um_per_px),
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
    return [
        (folder / LABELS_FILE, "labels"),
        (folder / LABELS_FIJI_FILE, "labels_fiji"),
        (folder / LABELS_CSV_FILE, "labels_csv"),
    ]


@dataclass(frozen=True)
class PlacedCells:
    """One channel's cells of one section, placed in the atlas, and whether a fit read it."""

    cells: SectionCells
    atlas_um: np.ndarray
    region_ids: np.ndarray
    fitted_on: bool


def write_cells(
    layout: JobLayout, section_id: str, placed: Sequence[PlacedCells], atlas: Any
) -> list[tuple[Path, str]]:
    """Write ``cells_ccf.csv`` of one section, or remove an earlier one when it has no cells now."""
    from langslice.core.atlas.tree import structure_table

    folder = layout.section_dir(section_id)
    path = folder / CELLS_FILE
    if not placed:
        if path.exists():
            path.unlink()
        return []
    folder.mkdir(parents=True, exist_ok=True)
    table = structure_table(atlas)
    with atomic_file(path, "w") as text:
        writer = csv.writer(text, lineterminator=LINE_END)
        writer.writerow(CELLS_COLUMNS)
        for held in placed:
            channel = held.cells.channel
            for index in range(held.cells.count):
                uid = int(held.region_ids[index])
                um = held.atlas_um[index]
                writer.writerow(
                    [
                        channel.name,
                        channel.marker or "",
                        int(held.cells.rows[index]),
                        round(float(held.cells.xy_px[index, 0]), 3),
                        round(float(held.cells.xy_px[index, 1]), 3),
                        *("" if not np.isfinite(v) else round(float(v), 2) for v in um),
                        uid,
                        str(table.get(uid, {}).get("acronym", "")) if uid else "",
                        str(held.fitted_on).lower(),
                    ]
                )
    return [(path, "cells")]


def write_section_maps(
    layout: JobLayout,
    maps: SectionMaps,
    atlas: Any,
    *,
    parameters_digest: str,
    deformation_record: str | None,
) -> list[tuple[Path, str]]:
    """Write one section's maps, their files at once; return ``(path, kind)`` of each file,
    removing a stale residual."""
    folder = layout.section_dir(maps.section_id)
    folder.mkdir(parents=True, exist_ok=True)
    info = {
        "section": maps.section_id,
        "grid_size": list(maps.grid_size),
        "full_resolution": maps.full_resolution,
        "um_per_px": maps.um_per_px,
        "pixel_to_atlas_um": maps.pixel_to_atlas_um.tolist(),
        "parameters_digest": parameters_digest,
        "written_by": f"LangSlice {langslice.__version__}",
    }
    residual_path = folder / RESIDUAL_FILE
    with ThreadPoolExecutor(3, thread_name_prefix="maps-file") as files_pool:
        coords_done = files_pool.submit(
            write_float_channels,
            folder / COORDS_FILE,
            np.moveaxis(maps.coords, -1, 0),
            ("axis0_um", "axis1_um", "axis2_um"),
            maps.um_per_px,
            {**info, "content": "atlas micrometres per pixel, NaN outside the atlas"},
        )
        labels_done = files_pool.submit(
            write_labels,
            folder,
            maps.labels,
            atlas,
            maps.um_per_px,
            {**info, "content": "atlas ids per pixel, 0 outside the atlas"},
        )
        residual_done = (
            None
            if maps.residual is None
            else files_pool.submit(
                write_float_channels,
                residual_path,
                np.moveaxis(maps.residual, -1, 0),
                ("d_row_px", "d_col_px"),
                maps.um_per_px,
                {
                    **info,
                    "content": "displacement (drow, dcol) in grid pixels: "
                    "atlas_um = pixel_to_atlas_um @ [row + drow, "
                    "col + dcol, 1]",
                    "deformation_record": deformation_record,
                },
            )
        )
        coords_done.result()
        labels_written = labels_done.result()
        if residual_done is not None:
            residual_done.result()
    written: list[tuple[Path, str]] = [(folder / COORDS_FILE, "coords"), *labels_written]
    if residual_done is not None:
        written.append((residual_path, "residual"))
    elif residual_path.exists():
        residual_path.unlink()
    record = {
        "format_version": MAPS_FORMAT_VERSION,
        **info,
        "deformation_record": deformation_record,
        "files": {
            kind: name
            for kind, name in SECTION_FILES.items()
            if kind != "maps" and (folder / name).exists()
        },
    }
    write_json_atomic(str(folder / MAPS_FILE), record)
    written.append((folder / MAPS_FILE, "maps"))
    return written


def write_landmarks(layout: JobLayout, state: Stack) -> None:
    """Derived readable pairs; always regenerated from state, never read back."""
    from langslice.core.geometry.landmarks import section_pairs, stale

    for section in state.slices:
        path = layout.section_dir(section.id) / "landmarks.json"
        if section.landmarks is None and not path.exists():
            continue
        pairs = [
            {**pair.to_json(), "stale": stale(state, section, pair)}
            for pair in section_pairs(section)
        ]
        write_json_atomic(
            str(path),
            {
                "format_version": 1,
                "section": section.id,
                "next_id": 1,
                **(section.landmarks.to_json() if section.landmarks is not None else {}),
                "pairs": pairs,
            },
        )


def placed_cells(
    workspace: Workspace,
    state: Stack,
    record: SectionRecord,
    frame: SectionFrame,
    warp: DeformableRecord | None,
) -> tuple[list[PlacedCells], list[dict[str, str]]]:
    """Each cell channel's cells placed in the atlas, and each channel left unread."""
    from langslice.core.geometry.transforms import AffineTransform
    from langslice.core.sections.cells import fitting_channels, section_cells

    channels = workspace.settings.cell_channels
    fitted = set(fitting_channels(record, channels))
    ids = [section.id for section in state.slices]
    out: list[PlacedCells] = []
    unread: list[dict[str, str]] = []
    for channel in channels:
        try:
            cells = section_cells(workspace, channel, record.id, ids)
        except (OSError, ValueError, KeyError) as exc:
            unread.append({"id": record.id, "channel": channel.name, "reason": str(exc)})
            continue
        if cells is None:
            continue
        to_native = frame.to_native(warp, with_inverse=False) @ AffineTransform(frame.grid().affine)
        um, regions = frame.place(to_native.transform_points(cells.xy_px[:, :2]))
        out.append(PlacedCells(cells, um, regions, fitted_on=channel.name in fitted))
    return out, unread


def section_maps(
    placed: Placed, record: SectionRecord, *, full_resolution: bool = False
) -> SectionMaps:
    """One section's maps as :class:`Maps` writes them, in memory and written nowhere.

    ``ValueError`` saying why for a section without a placement, or whose applied record or
    image file cannot be read.
    """
    problem = placement_problem(placed.state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    frame = section_frame(placed.state, placed.workspace, record)
    warp, _stored = placed.warp(record)
    return compute_maps(placed.workspace, frame, warp, full_resolution=full_resolution)


def _as_read(placed: Placed, state: Stack, record: SectionRecord) -> bool:
    """Whether *record* in *state* (the job's now) is as the export read it."""
    from langslice.core.stack.record_store import linear_key

    before = placed.state.by_id(record.id)
    return before is not None and (
        linear_key(state, record),
        record.model_dump(mode="json"),
    ) == (linear_key(placed.state, before), before.model_dump(mode="json"))


@dataclass(frozen=True)
class SectionOutcome:
    """What the maps export came to for one section: the files it wrote (or lists), whether it
    is among the sections done, why it was skipped, the channels its fit read, and the cell
    channels it could not place."""

    files: list[tuple[str, str]] = field(default_factory=list)
    done: bool = False
    skipped: dict[str, str] | None = None
    circular: dict[str, Any] | None = None
    cells_skipped: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class LoadedSection:
    """A placed section's frame and applied deformation, with the folder it is stored in."""

    frame: SectionFrame
    warp: DeformableRecord | None
    stored: str | None


def _load_section(placed: Placed, record: SectionRecord) -> LoadedSection | str:
    """*record*'s frame and applied deformation, or why they cannot be read."""
    try:
        frame = section_frame(placed.state, placed.workspace, record)
        warp, stored = placed.warp(record)
    except (OSError, ValueError) as exc:
        return str(exc)
    return LoadedSection(frame, warp, stored)


def _read_ahead(
    placed: Placed, records: Sequence[SectionRecord], pool: ThreadPoolExecutor
) -> Iterator[tuple[SectionRecord, LoadedSection | str]]:
    """Each of *records* with its frame and deformation, the next one read on *pool* while the
    caller works on this one."""
    ahead = [pool.submit(_load_section, placed, record) for record in records[:1]]
    for index, record in enumerate(records):
        current = ahead.pop(0)
        if index + 1 < len(records):
            ahead.append(pool.submit(_load_section, placed, records[index + 1]))
        yield record, current.result()


def _listed_files(
    placed: Placed, record: SectionRecord, warp: DeformableRecord | None
) -> list[tuple[str, str]]:
    """The files a section's maps would be written to (an export that writes nothing)."""
    folder = placed.job.layout.section_dir(record.id)
    names = dict(SECTION_FILES)
    if warp is None:
        names.pop("residual")
    if not placed.workspace.settings.cell_channels:
        names.pop("cells")
    return [(str(folder / name), kind) for kind, name in names.items()]


def _write_section(
    placed: Placed,
    record: SectionRecord,
    stored: str | None,
    maps: SectionMaps,
    cells: list[PlacedCells],
    unread: list[dict[str, str]],
    facts: dict[str, Any],
) -> SectionOutcome:
    """Write one section's maps and cells under the job lock, unless the section changed while
    its maps were computed."""
    job, workspace = placed.job, placed.workspace
    layout = job.layout
    atlas = workspace.atlas
    cells_skipped = list(unread)
    with job.writing():
        current = job.state.by_id(record.id)
        if current is None or not _as_read(placed, job.state, current):
            return SectionOutcome(
                skipped={
                    "id": record.id,
                    "reason": f"{RefusalCode.STALE_INPUT}: the section "
                    "changed while its maps were computed; export it again",
                },
                cells_skipped=cells_skipped,
            )
        entry = section_entry(job.state, workspace, layout, current, facts)
        try:
            cells_written = write_cells(layout, record.id, cells, atlas)
        except OSError as exc:
            logger.warning("Could not write the cells of %s", record.id, exc_info=True)
            cells_written = []
            cells_skipped.append({"id": record.id, "reason": str(exc)})
        try:
            written = cells_written + write_section_maps(
                layout,
                maps,
                atlas,
                parameters_digest=entry["parameters_digest"],
                deformation_record=stored,
            )
        except (OSError, ValueError) as exc:
            logger.warning("Could not write the maps of %s", record.id, exc_info=True)
            return SectionOutcome(
                skipped={"id": record.id, "reason": str(exc)}, cells_skipped=cells_skipped
            )
    fitted = [held.cells.channel.name for held in cells if held.fitted_on]
    return SectionOutcome(
        files=[(str(path), kind) for path, kind in written],
        done=True,
        circular={"id": record.id, "channels": fitted} if fitted else None,
        cells_skipped=cells_skipped,
    )


@dataclass(frozen=True)
class Maps:
    """Each placed section's maps, ``sections/<name>/``.

    Attributes
    ----------
    sections
        The ids of the sections written (every section when empty).
    full_resolution
        Whether the maps are on the image file's own pixels (else on the
        section's working copy, what every picture is drawn from).
    """

    name: str = "maps"
    label: str = "Region maps (.tif)"
    about: str = (
        "Each section's atlas region and atlas coordinates per pixel as TIFF files, for "
        "Python or any other program."
    )
    group: ExportGroup | None = ExportGroup.ANALYSE
    slow: str = ""
    sections: tuple[str, ...] = ()
    full_resolution: bool = False

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the maps into the job's section folders (*out* is not used).

        A section without a placement, or whose files cannot be read, is skipped with its reason.
        Each section's deformation is read ahead and its files are written while the next
        section's maps are computed; ``placed.progress`` hears of each section once its files
        are written or it is skipped.
        """
        from langslice.core.pictures.layers import atlas_facts

        started = time.perf_counter()
        workspace, state = placed.workspace, placed.state
        atlas = workspace.atlas
        facts = atlas_facts(atlas)
        chosen = set(self.sections)
        records = [record for record in state.in_order() if not chosen or record.id in chosen]
        outcomes: dict[str, SectionOutcome | Future[SectionOutcome]] = {}
        ready: list[SectionRecord] = []
        for record in records:
            problem = placement_problem(state, record)
            if problem is None:
                ready.append(record)
            else:
                outcomes[record.id] = SectionOutcome(skipped={"id": record.id, "reason": problem})
        finished = 0

        def one_more() -> None:
            nonlocal finished
            finished += 1
            placed.progress(finished, len(ready))

        placed.progress(finished, len(ready))
        with (
            ThreadPoolExecutor(1, thread_name_prefix="maps-read") as reader,
            ThreadPoolExecutor(1, thread_name_prefix="maps-write") as writer,
        ):
            writing: Future[SectionOutcome] | None = None
            for record, loaded in _read_ahead(placed, ready, reader):
                if isinstance(loaded, str):
                    outcomes[record.id] = SectionOutcome(
                        skipped={"id": record.id, "reason": loaded}
                    )
                    one_more()
                    continue
                if not placed.persist:
                    outcomes[record.id] = SectionOutcome(
                        files=_listed_files(placed, record, loaded.warp), done=True
                    )
                    one_more()
                    continue
                try:
                    maps = compute_maps(
                        workspace,
                        loaded.frame,
                        loaded.warp,
                        full_resolution=self.full_resolution,
                    )
                except (OSError, ValueError) as exc:
                    logger.warning("Could not compute the maps of %s", record.id, exc_info=True)
                    outcomes[record.id] = SectionOutcome(
                        skipped={"id": record.id, "reason": str(exc)}
                    )
                    one_more()
                    continue
                cells, unread = placed_cells(workspace, state, record, loaded.frame, loaded.warp)
                if writing is not None:
                    writing.result()
                    one_more()
                writing = writer.submit(
                    _write_section, placed, record, loaded.stored, maps, cells, unread, facts
                )
                outcomes[record.id] = writing
            if writing is not None:
                writing.result()
                one_more()
        files: list[tuple[str, str]] = []
        done: list[str] = []
        skipped: list[dict[str, str]] = []
        circular: list[dict[str, Any]] = []
        cells_skipped: list[dict[str, str]] = []
        for record in records:
            outcome = outcomes[record.id]
            if isinstance(outcome, Future):
                outcome = outcome.result()
            files += outcome.files
            if outcome.done:
                done.append(record.id)
            if outcome.skipped is not None:
                skipped.append(outcome.skipped)
            if outcome.circular is not None:
                circular.append(outcome.circular)
            cells_skipped += outcome.cells_skipped
        return Written(
            path=str(placed.job.layout.sections_dir),
            message=f"{len(done)} sections",
            files=files,
            sections=done,
            skipped=skipped,
            written=placed.persist,
            seconds=time.perf_counter() - started,
            facts={
                "full_resolution": bool(self.full_resolution),
                "circular": circular,
                "cells_skipped": cells_skipped,
            },
        )


@dataclass(frozen=True)
class Registration:
    """``registration.json`` and the layers' copy (see the module text)."""

    name: str = "registration"
    label: str = "registration.json"
    about: str = "Every section's registration in public units, and the layers' copy."
    group: ExportGroup | None = None
    slow: str = ""

    def write(self, placed: Placed, out: Path) -> Written:
        """Write them under the job lock from the stack as it then stands."""
        started = time.perf_counter()
        job = placed.job
        layout = job.layout
        target = layout.folder / REGISTRATION_FILE
        if not placed.persist:
            return Written(path=str(target), files=[(str(target), "registration")], written=False)
        files: list[tuple[str, str]] = []
        with job.writing():
            state = job.state
            path = write_registration(layout, state, placed.workspace)
            if path is not None:
                files.append((str(path), "registration"))
            if any(record.layers for record in state.slices):
                from langslice.job.layer_store import export_layers

                files += [
                    (str(layout.resolve(relative)), "layer")
                    for relative in export_layers(layout, state)
                ]
        return Written(
            path=str(target),
            files=files,
            sections=[record.id for record in state.in_order()],
            seconds=time.perf_counter() - started,
        )
