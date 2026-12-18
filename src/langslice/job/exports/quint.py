"""A job's registrations as QUINT JSON (QuickNII / VisuAlign), and back.

The QUINT anchoring vector ``[ox, oy, oz, ux, uy, uz, vx, vy, vz]`` defines
how a 2-D section image maps into a 3-D atlas reference volume:"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from langslice import __version__
from langslice.core.atlas.images import AUGMENTED_AP_OFFSET_MM, AUGMENTED_ATLAS
from langslice.core.maps.section_maps import (
    marker_grid,
    placed_sections,
    residual_markers,
    section_frame,
)
from langslice.core.sections.images import PREPROCESSED, image_plane
from langslice.job.exports.exporter import ExportGroup, Placed, Written, nothing_placed
from langslice.runtime import executor
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack

logger = logging.getLogger(__name__)

_KNOWN_TARGETS: dict[str, str] = {
    "allen_mouse_25um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "allen_mouse_10um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "allen_mouse_50um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "allen_mouse_100um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "whs_sd_rat_39um": "WHS_Rat_v4_39um.cutlas",
    AUGMENTED_ATLAS: "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "kim_unified_25um": "Kim_UnifiedMouse_v1_25um.cutlas",
}
_TARGET_RESOLUTION_UM: dict[str, float] = {
    "ABA_Mouse_CCFv3_2017_25um.cutlas": 25.0,
}


_CCFV3_25UM_SHAPE = (528, 320, 456)


def _on_allen_grid(atlas: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """The Allen 25 um record and shift for the augmented atlas, else the atlas itself."""
    shift = np.zeros(3)
    if atlas.get("name") != AUGMENTED_ATLAS:
        return atlas, shift
    orientation = str(atlas["orientation"])
    if orientation != "asr":
        raise ValueError(f"{AUGMENTED_ATLAS}: expected orientation asr, got {orientation}")
    shift[0] = AUGMENTED_AP_OFFSET_MM * 1000.0
    return {**atlas, "name": "allen_mouse_25um", "shape": list(_CCFV3_25UM_SHAPE)}, shift


@dataclass
class AnchoringVector:
    """Nine-element anchoring vector used by QuickNII / VisuAlign / Nutil."""

    ox: float
    oy: float
    oz: float
    ux: float
    uy: float
    uz: float
    vx: float
    vy: float
    vz: float

    def to_list(self) -> list[float]:
        return [
            self.ox,
            self.oy,
            self.oz,
            self.ux,
            self.uy,
            self.uz,
            self.vx,
            self.vy,
            self.vz,
        ]


@dataclass
class SliceExport:
    """Single slice entry in a QUINT JSON."""

    filename: str
    anchoring: AnchoringVector
    width: int
    height: int
    nr: int = 1
    markers: list[Any] = field(default_factory=list)


@dataclass
class QUINTExport:
    """Top-level QUINT / ABBA JSON structure."""

    target: str
    slices: list[SliceExport]
    name: str = ""
    aligner: str = f"langslice_{__version__}"


def _resolve_target(atlas_name: str) -> str:
    """Map a BrainGlobe atlas name to a ``.cutlas`` target identifier."""
    if atlas_name in _KNOWN_TARGETS:
        return _KNOWN_TARGETS[atlas_name]
    return f"{atlas_name}.cutlas"


def to_target_grid(
    anchoring: AnchoringVector, atlas_name: str, resolution_um: Sequence[float]
) -> AnchoringVector:
    """*anchoring* in the atlas's voxel space, in its QuickNII target's voxel space."""
    target = _TARGET_RESOLUTION_UM.get(_resolve_target(atlas_name))
    sizes = {float(value) for value in resolution_um}
    if target is None or sizes == {target}:
        return anchoring
    if len(sizes) != 1:
        raise ValueError(f"{atlas_name}: anisotropic voxels cannot be exported to its target")
    factor = sizes.pop() / target
    return AnchoringVector(*(round(float(value) * factor, 6) for value in anchoring.to_list()))


def export_to_dict(export: QUINTExport) -> dict[str, Any]:
    """Serialise a :class:`QUINTExport` to a JSON-ready dict."""
    return {
        "name": export.name,
        "target": export.target,
        "aligner": export.aligner,
        "slices": [
            {
                "filename": s.filename,
                "anchoring": s.anchoring.to_list(),
                "height": s.height,
                "width": s.width,
                "nr": s.nr,
                "markers": s.markers,
            }
            for s in export.slices
        ],
    }


QUICKNII_ORIGIN = "lpi"
VOXEL_EDGE_TO_CENTRE = 0.5

_AXIS_OF_LETTER = {"a": "ap", "p": "ap", "s": "dv", "i": "dv", "l": "ml", "r": "ml"}


def _quicknii_spaces(atlas: dict[str, Any]) -> tuple[Any, Any]:
    from brainglobe_space import AnatomicalSpace

    orientation = str(atlas["orientation"])
    shape = [int(v) for v in atlas["shape"]]
    index = {_AXIS_OF_LETTER[letter]: axis for axis, letter in enumerate(orientation)}
    quicknii_shape = tuple(shape[index[name]] for name in ("ml", "ap", "dv"))
    return (
        AnatomicalSpace(orientation, shape=tuple(shape)),
        AnatomicalSpace(QUICKNII_ORIGIN, shape=quicknii_shape),
    )


def atlas_um_to_quicknii_points(points_um: Any, atlas: dict[str, Any]) -> np.ndarray:
    """BrainGlobe atlas micrometres (``(n, 3)``) as QuickNII voxel coordinates."""
    atlas, shift = _on_allen_grid(atlas)
    bg_space, quicknii_space = _quicknii_spaces(atlas)
    resolution = np.asarray(atlas["resolution_um"], dtype=np.float64)
    edges = (np.asarray(points_um, dtype=np.float64).reshape(-1, 3) - shift) / resolution
    edges = edges + VOXEL_EDGE_TO_CENTRE
    return np.asarray(bg_space.map_points_to(quicknii_space, edges), dtype=np.float64)


def quicknii_points_to_atlas_um(points: Any, atlas: dict[str, Any]) -> np.ndarray:
    """The inverse of :func:`atlas_um_to_quicknii_points`.

    For the augmented atlas the anchoring is on the Allen grid and the micrometres are the
    augmented atlas's (0.35 mm further from the front).
    """
    atlas, shift = _on_allen_grid(atlas)
    bg_space, quicknii_space = _quicknii_spaces(atlas)
    forward = np.asarray(bg_space.transformation_matrix_to(quicknii_space), dtype=np.float64)
    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    homogeneous = np.column_stack([values, np.ones(len(values))])
    edges = (np.linalg.inv(forward) @ homogeneous.T).T[:, :3]
    resolution = np.asarray(atlas["resolution_um"], dtype=np.float64)
    return (edges - VOXEL_EDGE_TO_CENTRE) * resolution + shift


def quicknii_target(atlas_name: str) -> str:
    """The QuickNII ``.cutlas`` target a BrainGlobe atlas is exported to."""
    return _resolve_target(atlas_name)


def from_target_grid(
    anchoring: Sequence[float], atlas_name: str, resolution_um: Sequence[float]
) -> list[float]:
    """The inverse of :func:`to_target_grid`, not rounded."""
    target = _TARGET_RESOLUTION_UM.get(_resolve_target(atlas_name))
    sizes = {float(value) for value in resolution_um}
    values = [float(value) for value in anchoring]
    if target is None or sizes == {target}:
        return values
    if len(sizes) != 1:
        raise ValueError(f"{atlas_name}: anisotropic voxels cannot be read from its target")
    factor = target / sizes.pop()
    return [value * factor for value in values]


def anchoring_from_pixel_map(
    pixel_to_atlas_um: Any,
    width: int,
    height: int,
    atlas: dict[str, Any],
) -> AnchoringVector:
    """The QuickNII anchoring of an image whose pixel ``[row, col, 1]`` maps by *pixel_to_atlas_um*.

    QuickNII measures the image from its top-left CORNER as fractions of width and height:
    ``atlas = o + u * x/W + v * y/H``.
    """
    matrix = np.asarray(pixel_to_atlas_um, dtype=np.float64)
    corner = matrix @ np.array([-0.5, -0.5, 1.0])
    right = corner + matrix[:, 1] * float(width)
    down = corner + matrix[:, 0] * float(height)
    o, top_right, bottom_left = atlas_um_to_quicknii_points(np.stack([corner, right, down]), atlas)
    u, v = top_right - o, bottom_left - o
    return AnchoringVector(*(round(float(value), 6) for value in (*o, *u, *v)))


SHEAR_TOLERANCE_PX = 0.01
SHEAR_MARKER_DIVISIONS = 2


def perpendicular_anchoring(anchoring: AnchoringVector) -> AnchoringVector:
    """Make an anchoring's ``u`` and ``v`` perpendicular, as near as can be."""
    values = np.asarray(anchoring.to_list(), dtype=np.float64)
    origin, u, v = values[:3], values[3:6], values[6:]
    u1 = float(np.linalg.norm(u))
    if u1 == 0.0:
        raise ValueError("the anchoring's u is zero")
    e1 = u / u1
    v1 = _dot(v, e1)
    across = v - v1 * e1
    v2 = float(np.linalg.norm(across))
    if v2 <= 1e-9 * float(np.linalg.norm(v)):
        raise ValueError("the anchoring's v is parallel to its u")
    e2 = across / v2

    angle = 0.5 * math.atan2(-2.0 * v1 * v2, u1 * u1 + v2 * v2 - v1 * v1)
    r1 = math.cos(angle) * e1 + math.sin(angle) * e2
    r2 = math.cos(angle) * e2 - math.sin(angle) * e1
    new_u = _dot(r1, u) * r1
    new_v = _dot(r2, v) * r2
    new_origin = origin + (u + v - new_u - new_v) / 2.0
    numbers = np.concatenate([new_origin, new_u, new_v])
    values = cast("list[float]", numbers.tolist())
    return AnchoringVector(*(round(value, 6) for value in values))


def _dot(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    """Return the dot product of two vectors."""
    return (a @ b).item()


def anchoring_pixel_map(
    source: AnchoringVector,
    target: AnchoringVector,
    width: int,
    height: int,
) -> np.ndarray:
    """Map an image point under one anchoring to the point under another."""
    old = np.asarray(source.to_list(), dtype=np.float64)
    new = np.asarray(target.to_list(), dtype=np.float64)
    new_axes = np.column_stack([new[3:6] / width, new[6:] / height])
    old_affine = np.column_stack([old[3:6] / width, old[6:] / height, old[:3] - new[:3]])
    change = np.linalg.pinv(new_axes) @ old_affine
    return np.vstack([change, [0.0, 0.0, 1.0]])


def markers_on_anchoring(
    markers: Sequence[Sequence[float]],
    exact: AnchoringVector,
    anchoring: AnchoringVector,
    size: tuple[int, int],
) -> list[list[float]]:
    """Carry VisuAlign markers from one anchoring onto another."""
    width, height = size
    change = anchoring_pixel_map(exact, anchoring, width, height)
    rows = np.asarray(markers, dtype=np.float64).reshape(-1, 4)
    if not len(rows):
        corners = np.array(
            [[0.0, 0.0, 1.0], [width, 0.0, 1.0], [0.0, height, 1.0], [width, height, 1.0]]
        )
        moved = corners @ change.T
        if np.abs(moved - corners).max() <= SHEAR_TOLERANCE_PX:
            return []
        grid_x, grid_y = marker_grid((width, height), divisions=SHEAR_MARKER_DIVISIONS)
        rows = np.column_stack([grid_x, grid_y, grid_x, grid_y])
    points = np.column_stack([rows[:, :2], np.ones(len(rows))])
    rows[:, :2] = (points @ change.T)[:, :2]
    return [list(map(float, row)) for row in rows]


def job_export(
    sections: Sequence[dict[str, Any]],
    atlas: dict[str, Any],
    *,
    name: str = "",
    write_markers: bool = False,
) -> dict[str, Any]:
    """Write a job's placed sections as QuickNII / VisuAlign JSON.

    Every anchoring is the section's exact one made perpendicular
    (:func:`perpendicular_anchoring`), which QuickNII and VisuAlign show as
    written. With *write_markers* (``visualign.json``) each section's
    markers carry what that drops, so the file reproduces LangSlice's
    mapping in every reader; without them (``quicknii.json``) the file
    holds the perpendicular placement only.

    Parameters
    ----------
    sections
        One row per section: ``filename``, ``width``, ``height``, ``nr``,
        ``pixel_to_atlas_um`` and optionally ``markers`` (VisuAlign's
        ``[x, y, nx, ny]`` against the exact anchoring).
    atlas
        The atlas record of ``registration.json``.
    """
    atlas_name = cast("str", atlas["name"])
    slices: list[SliceExport] = []
    resolution = cast("list[float]", atlas["resolution_um"])
    for entry in sections:
        size = cast("tuple[int, int]", (entry["width"], entry["height"]))
        exact = to_target_grid(
            anchoring_from_pixel_map(entry["pixel_to_atlas_um"], *size, atlas),
            atlas_name,
            resolution,
        )
        anchoring = perpendicular_anchoring(exact)
        markers: list[list[float]] = []
        if write_markers:
            given = cast("list[list[float]]", entry.get("markers") or [])
            markers = markers_on_anchoring(given, exact, anchoring, size)
        filename = cast("str", entry["filename"])
        slices.append(
            SliceExport(
                filename=os.path.basename(filename),
                anchoring=anchoring,
                width=size[0],
                height=size[1],
                nr=cast("int", entry["nr"]),
                markers=markers,
            )
        )
    return export_to_dict(QUINTExport(target=_resolve_target(atlas_name), slices=slices, name=name))


QUICKNII_FILE = "quicknii.json"
VISUALIGN_FILE = "visualign.json"
SECTION_NUMBER = re.compile(r"_s(\d+)")
NUMBER_DIGITS = 3
PNG_COMPRESSION = 1
SECTION_COST = executor.Cost(cpu=0)


def base_name(filename: str) -> str:
    """The last path component of *filename* (``/`` and ``\\`` both separate)."""
    return re.split(r"[\\/]", filename)[-1]


def section_number(filename: str) -> int | None:
    """The one ``_sNNN`` section number in *filename*'s base name, else None."""
    found = SECTION_NUMBER.findall(os.path.splitext(base_name(filename))[0])
    return int(found[0]) if len(found) == 1 else None


def section_numbers(filenames: Sequence[str]) -> list[int]:
    """Number the exported sections."""
    parsed = [section_number(name) for name in filenames]
    numbers = [number for number in parsed if number is not None]
    if len(numbers) == len(parsed) and len(set(numbers)) == len(numbers):
        return numbers
    return list(range(1, len(filenames) + 1))


def copy_filename(filename: str, number: int) -> str:
    """Name the PNG copy of a section image."""
    stem = Path(filename).stem
    if section_number(filename) == number:
        return f"{stem}.png"
    return f"{stem}_s{number:0{NUMBER_DIGITS}d}.png"


def write_copy(folder: Path, copy: tuple[str, np.ndarray]) -> Path:
    """Write one PNG copy of a section image in *folder*."""
    name, pixels = copy
    path = folder / name
    with atomic_file(path) as handle:
        Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(
            handle, format="PNG", compress_level=PNG_COMPRESSION
        )
    return path


def write_copies(
    folder: Path,
    copies: Sequence[tuple[str, np.ndarray]],
    previous: Iterable[str],
) -> list[Path]:
    """Write the PNG copies, all at once, and remove the ones an earlier export left."""
    written = executor.map(partial(write_copy, folder), copies, cost=SECTION_COST)
    keep = {name for name, _pixels in copies}
    for name in previous:
        base = Path(name).name
        stale = folder / base
        if base in keep or stale.suffix.lower() != ".png" or not stale.is_file():
            continue
        try:
            stale.unlink()
        except OSError:
            logger.warning("Could not remove the old copy %s", stale, exc_info=True)
    return written


def quint_copies(exports_dir: Path) -> list[str]:
    """Return the image filenames the folder's ``quicknii.json`` names."""
    try:
        document = json.loads((exports_dir / QUICKNII_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    slices = document.get("slices") if isinstance(document, dict) else None
    if not isinstance(slices, list):
        return []
    names: list[str] = []
    for entry in slices:
        name = entry.get("filename") if isinstance(entry, dict) else None
        if isinstance(name, str) and Path(name).name:
            names.append(Path(name).name)
    return names


QUINT_FILES = ((QUICKNII_FILE, "quicknii", False), (VISUALIGN_FILE, "visualign", True))


def stack_numbers(state: Stack) -> dict[str, int]:
    """Section id -> its number in the QUINT files, in stack order."""
    ids = [record.id for record in state.in_order()]
    return dict(zip(ids, section_numbers(ids), strict=True))


def quint_paths(state: Stack, out: Path) -> list[tuple[str, str]]:
    """``(path, kind)`` of the files :func:`write_quint` would write in *out*."""
    numbers = stack_numbers(state)
    paths = [
        (str(out / copy_filename(record.id, numbers[record.id])), "quint_image")
        for record in placed_sections(state)
    ]
    paths += [(str(out / name), kind) for name, kind, _markers in QUINT_FILES]
    return paths


@dataclass(frozen=True)
class _Gathered:
    """One placed section on its way into the QUINT files: its row and its image copy."""

    section: str
    row: dict[str, Any]
    copy: tuple[str, np.ndarray] | None


def _gather(
    placed: Placed, numbers: dict[str, int], framed: tuple[SectionRecord, SectionFrame]
) -> _Gathered | None:
    """Read one section's deformation and image for the files; None when it cannot be read."""
    record, frame = framed
    try:
        warp, _stored = placed.warp(record)
        markers = [] if warp is None else residual_markers(frame, warp)
    except (OSError, ValueError):
        logger.warning("Not exported: %s", record.id, exc_info=True)
        return None
    number = numbers[record.id]
    copy_name = copy_filename(record.id, number)
    row = {
        "filename": copy_name,
        "nr": number,
        "width": frame.file_size[0],
        "height": frame.file_size[1],
        "pixel_to_atlas_um": frame.pixel_to_atlas_um(),
        "markers": markers,
    }
    try:
        copy = (copy_name, image_plane(placed.workspace, record, PREPROCESSED))
    except (OSError, ValueError):
        logger.warning("No image copy of %s", record.id, exc_info=True)
        copy = None
    return _Gathered(record.id, row, copy)


def write_quint(placed: Placed, out: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """Write the stack's QUINT files and image copies in *out*; nothing if no section is placed."""
    from langslice.core.pictures.layers import atlas_facts

    state, workspace = placed.state, placed.workspace
    facts = atlas_facts(workspace.atlas)
    files: list[tuple[str, str]] = []
    framed: list[tuple[SectionRecord, SectionFrame]] = []
    for record in placed_sections(state):
        try:
            framed.append((record, section_frame(state, workspace, record)))
        except (OSError, ValueError):
            logger.warning("Not exported: %s", record.id, exc_info=True)
    gathered = [
        entry
        for entry in executor.map(
            partial(_gather, placed, stack_numbers(state)), framed, cost=SECTION_COST
        )
        if entry is not None
    ]
    if not gathered:
        return files, []
    rows = [entry.row for entry in gathered]
    sections = [entry.section for entry in gathered]
    copies = [entry.copy for entry in gathered if entry.copy is not None]
    previous = quint_copies(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        written = write_copies(out, copies, previous)
        files += [(str(path), "quint_image") for path in written]
    except OSError:
        logger.warning("Could not write the QUINT image copies", exc_info=True)
    for name, kind, with_markers in QUINT_FILES:
        path = out / name
        try:
            document = job_export(rows, facts, write_markers=with_markers)
            write_json_atomic(str(path), document)
        except (OSError, ValueError, KeyError):
            logger.warning("Could not write %s", name, exc_info=True)
            continue
        files.append((str(path), kind))
    return files, sections


@dataclass(frozen=True)
class Quint:
    """QuickNII and VisuAlign: both files and their images, written together.

    Attributes
    ----------
    opens
        The file the format's program opens, ``<opens>.json`` (the format's own name when
        blank): PyNutil reads ``visualign.json``.
    """

    name: str
    label: str
    about: str
    group: ExportGroup | None = ExportGroup.ADJUST
    slow: str = ""
    opens: str = ""

    def write(self, placed: Placed, out: Path) -> Written:
        """Write both QUINT files and the images (``PRECONDITION`` when no section is placed)."""
        started = time.perf_counter()
        opens = out / f"{self.opens or self.name}.json"
        if not placed.persist:
            return Written(path=str(opens), files=quint_paths(placed.state, out), written=False)
        files, sections = write_quint(placed, out)
        if str(opens) not in {path for path, _kind in files}:
            raise nothing_placed()
        count = sum(1 for path, kind in files if kind == "quint_image")
        return Written(
            path=str(opens),
            message=f"{count} sections",
            files=files,
            sections=sections,
            seconds=time.perf_counter() - started,
        )
