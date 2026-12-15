"""The job folder's public files: ``registration.json`` and each section's maps.

``docs/reference/file_formats.md`` describes every field. ``state.json`` stays the
job's one working source; what is written here is derived from it, in
public units, for scripts and other programs, and is never read back as
input:

- ``registration.json`` (top of the job folder): every section's
  registration parameters (atlas, pixel size, plane, orientation, in-plane
  affine, the applied deformation's record) and, for a placed section, the
  matrix from the image file's pixels ``[row, col, 1]`` to BrainGlobe atlas
  micrometres, plus the section's derived files. Small; rewritten atomically
  on every checkpoint (:func:`write_registration`, called by
  ``Job.checkpoints``).
- per section (``sections/<name>/``), on demand only (``export_maps``,
  :func:`write_section_maps`; submit does not write them): ``coords.tif``,
  ``labels.tif``, ``labels_fiji.tif`` + ``labels.csv`` (wherever the
  section maps into the atlas volume), ``residual.tif`` (only with a deformation)
  and ``maps.json`` (what the maps were written from: grid, matrix, the
  parameters' digest).
- ``cells_ccf.csv`` per section, with the maps, when the job has cell maps
  (``inputs.cells``; :func:`write_cells`): every cell of every channel with
  its atlas micrometres and region, and whether a fit of the section's
  current registration read that channel's image (``fitted_on``).

Writers never raise into a write of the state: a failure is logged (and the
section's entry says why it has no matrix).

Two exporters write them on demand (:mod:`langslice.job.exports.exporter`):
:class:`Maps` (the ``export_maps`` verb's per-section maps) and
:class:`Registration` (``registration.json`` again, so it lists the files
just written, and ``exports/layers/``: a copy of the layers scripts left on
the sections, with a manifest, :func:`langslice.job.layer_store.export_layers`,
only when a section has layers). :func:`section_maps` computes one section's
maps in memory, writing nothing.

The maps are computed OUTSIDE the job lock, from the copy of the stack the
export read, and each section's are written under it only when that
section and the stack's plane are as they were read; a changed section is
skipped as ``STALE_INPUT``.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import logging
import subprocess
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import langslice
from langslice.core.jsonable import to_jsonable
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.refusal import RefusalCode
from langslice.job.exports.exporter import Placed, Written, applied_deformation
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
    from langslice.core.stack.section import Section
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
    """The code this process runs, read once: the git commit of the LangSlice
    checkout it was imported from and whether that checkout had uncommitted
    changes; ``commit`` null outside a git checkout (an installed package)."""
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
    record: Section,
    atlas: dict[str, Any] | None,
) -> dict[str, Any]:
    """The section's registration parameters in public units (the truth, as
    ``state.json`` holds it)."""
    transform = record.transform
    held = applied_deformation(state, record)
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
    record: Section,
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
        "source": source(),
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
    """The image folder as ``job.json`` stores it: the job folder's parent
    (:data:`~langslice.job.folder.layout.IMAGES_ARE_PARENT`) for the default
    job
    folder, so the file stays right when the folder moves with its images;
    else the absolute path."""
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
    """An ImageJ hyperstack of float32 channels ``(channels, rows, cols)``,
    calibrated in micrometres, *info* as JSON in its Info property."""
    import tifffile

    data = np.ascontiguousarray(planes, dtype=np.float32)
    ranges: list[float] = []
    for plane in data:
        finite = plane[np.isfinite(plane)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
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
    """``labels.tif`` (uint32 atlas ids), ``labels_fiji.tif`` (uint16 dense
    index, with an ImageJ lookup table giving indexes 1-255 their atlas
    colours) and ``labels.csv`` (index, id, acronym, name, r, g, b, every
    index)."""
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
    """One channel's cells of one section, placed in the atlas.

    Parameters
    ----------
    cells
        The cells, in the section file's pixels.
    atlas_um
        ``(N, 3)`` atlas micrometres, the atlas's axis order; NaN outside the atlas.
    region_ids
        ``(N,)`` atlas ids; 0 outside the atlas.
    fitted_on
        Whether a fit of the section's current registration read this channel's image.
    """

    cells: SectionCells
    atlas_um: np.ndarray
    region_ids: np.ndarray
    fitted_on: bool


def write_cells(
    layout: JobLayout, section_id: str, placed: Sequence[PlacedCells], atlas: Any
) -> list[tuple[Path, str]]:
    """Write ``cells_ccf.csv`` of one section (:data:`CELLS_COLUMNS`, one row per cell: the
    channel, its marker, the cell's row in its table or label in its mask, its file pixel,
    atlas micrometres, atlas id and acronym, and ``fitted_on``); remove one left by an
    earlier export when the section has no cells now."""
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
    """Write one section's maps (see the module text); return ``(path, kind)``
    of every file written. A residual left by an earlier export is removed
    when the section has no deformation now."""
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
    written: list[tuple[Path, str]] = []
    write_float_channels(
        folder / COORDS_FILE,
        np.moveaxis(maps.coords, -1, 0),
        ("axis0_um", "axis1_um", "axis2_um"),
        maps.um_per_px,
        {**info, "content": "atlas micrometres per pixel, NaN outside the atlas"},
    )
    written.append((folder / COORDS_FILE, "coords"))
    written += write_labels(
        folder,
        maps.labels,
        atlas,
        maps.um_per_px,
        {**info, "content": "atlas ids per pixel, 0 outside the atlas"},
    )
    residual_path = folder / RESIDUAL_FILE
    if maps.residual is not None:
        write_float_channels(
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
    record: Section,
    frame: SectionFrame,
    warp: DeformableRecord | None,
) -> tuple[list[PlacedCells], list[dict[str, str]]]:
    """Every cell channel's cells of the section, placed in the atlas through its current
    registration, each marked when a fit of that registration read the channel's image
    (:func:`langslice.core.sections.cells.fitting_channels`); and each channel whose file
    could not be read, with why."""
    from langslice.core.geometry.transforms import AffineTransform
    from langslice.core.sections.cells import fitting_channels, section_cells, section_ids_of

    channels = workspace.settings.cell_channels
    fitted = set(fitting_channels(record, channels))
    ids = section_ids_of(state)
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
        to_native = frame.to_native(warp) @ AffineTransform(frame.grid().affine)
        um, regions = frame.place(to_native.transform_points(cells.xy_px[:, :2]))
        out.append(PlacedCells(cells, um, regions, fitted_on=channel.name in fitted))
    return out, unread


def section_maps(placed: Placed, record: Section, *, full_resolution: bool = False) -> SectionMaps:
    """One section's maps as :class:`Maps` writes them, in memory and written
    nowhere (:class:`langslice.core.maps.section_maps.SectionMaps`); ``ValueError``
    saying why for a section without a placement, or whose applied record or
    image file cannot be read."""
    from langslice.core.maps import section_maps as maps

    problem = placement_problem(placed.state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    frame = section_frame(placed.state, placed.workspace, record)
    warp, _stored = placed.warp(record)
    return maps.section_maps(placed.workspace, frame, warp, full_resolution=full_resolution)


def _as_read(placed: Placed, state: Stack, record: Section) -> bool:
    """Whether *record* in *state* (the job's now) is as the export read it."""
    from langslice.core.stack.record_store import linear_key

    before = placed.state.by_id(record.id)
    return before is not None and (
        linear_key(state, record),
        record.model_dump(mode="json"),
    ) == (linear_key(placed.state, before), before.model_dump(mode="json"))


@dataclass(frozen=True)
class Maps:
    """Each placed section's maps, ``sections/<name>/`` (see the module text).

    Attributes
    ----------
    sections
        The ids of the sections written (every section when empty).
    full_resolution
        Whether the maps are on the image file's own pixels (else on the
        section's working copy, what every picture is drawn from).
    """

    name: str = "maps"
    label: str = "Section maps"
    about: str = "Each section's atlas coordinates, region labels and residual as TIFF files."
    menu: bool = False
    slow: str = ""
    sections: tuple[str, ...] = ()
    full_resolution: bool = False

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the maps into the job's section folders (*out* is not
        used: the maps are the job's own). A section without a placement
        (no position or transform), or whose files cannot be read, is
        skipped with its reason."""
        from langslice.core.pictures.layers import atlas_facts

        started = time.perf_counter()
        job, workspace, state = placed.job, placed.workspace, placed.state
        layout = job.layout
        atlas = workspace.atlas
        facts = atlas_facts(atlas)
        chosen = set(self.sections)
        files: list[tuple[str, str]] = []
        done: list[str] = []
        skipped: list[dict[str, str]] = []
        circular: list[dict[str, Any]] = []
        cells_skipped: list[dict[str, str]] = []
        for record in state.in_order():
            if chosen and record.id not in chosen:
                continue
            problem = placement_problem(state, record)
            if problem is not None:
                skipped.append({"id": record.id, "reason": problem})
                continue
            try:
                frame = section_frame(state, workspace, record)
                warp, stored = placed.warp(record)
            except (OSError, ValueError) as exc:
                skipped.append({"id": record.id, "reason": str(exc)})
                continue
            if not placed.persist:
                folder = layout.section_dir(record.id)
                names = dict(SECTION_FILES)
                if warp is None:
                    names.pop("residual")
                if not workspace.settings.cell_channels:
                    names.pop("cells")
                files += [(str(folder / name), kind) for kind, name in names.items()]
                done.append(record.id)
                continue
            try:
                maps = section_maps(placed, record, full_resolution=self.full_resolution)
            except (OSError, ValueError) as exc:
                logger.warning("Could not compute the maps of %s", record.id, exc_info=True)
                skipped.append({"id": record.id, "reason": str(exc)})
                continue
            cells, unread = placed_cells(workspace, state, record, frame, warp)
            cells_skipped += unread
            with job.writing():
                current = job.state.by_id(record.id)
                if current is None or not _as_read(placed, job.state, current):
                    skipped.append(
                        {
                            "id": record.id,
                            "reason": f"{RefusalCode.STALE_INPUT}: the section "
                            "changed while its maps were computed; export it again",
                        }
                    )
                    continue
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
                    skipped.append({"id": record.id, "reason": str(exc)})
                    continue
            fitted = [held.cells.channel.name for held in cells if held.fitted_on]
            if fitted:
                circular.append({"id": record.id, "channels": fitted})
            files += [(str(path), kind) for path, kind in written]
            done.append(record.id)
        return Written(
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
    menu: bool = False
    slow: str = ""

    def write(self, placed: Placed, out: Path) -> Written:
        """Write them under the job lock, from the stack as it then stands
        (``registration.json`` is the job's own: *out* holds the layers)."""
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
