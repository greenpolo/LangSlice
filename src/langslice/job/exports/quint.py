"""A job's registrations as QUINT JSON (QuickNII / VisuAlign), and back.

The QUINT anchoring vector ``[ox, oy, oz, ux, uy, uz, vx, vy, vz]`` defines
how a 2-D section image maps into a 3-D atlas reference volume."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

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
from langslice.job.exports.placed import Placed, Skipped, Written, nothing_placed, split
from langslice.runtime import executor
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord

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


def quicknii_target(atlas_name: str) -> str:
    """The QuickNII ``.cutlas`` target a BrainGlobe atlas is exported to."""
    if atlas_name in _KNOWN_TARGETS:
        return _KNOWN_TARGETS[atlas_name]
    return f"{atlas_name}.cutlas"


def to_target_grid(
    anchoring: list[float], atlas_name: str, resolution_um: Sequence[float]
) -> list[float]:
    """*anchoring* in the atlas's voxel space, in its QuickNII target's voxel space."""
    target = _TARGET_RESOLUTION_UM.get(quicknii_target(atlas_name))
    sizes = {float(value) for value in resolution_um}
    if target is None or sizes == {target}:
        return anchoring
    if len(sizes) != 1:
        raise ValueError(f"{atlas_name}: anisotropic voxels cannot be exported to its target")
    factor = sizes.pop() / target
    return [round(float(value) * factor, 6) for value in anchoring]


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


def from_target_grid(
    anchoring: Sequence[float], atlas_name: str, resolution_um: Sequence[float]
) -> list[float]:
    """The inverse of :func:`to_target_grid`, not rounded."""
    target = _TARGET_RESOLUTION_UM.get(quicknii_target(atlas_name))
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
) -> list[float]:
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
    return [round(float(value), 6) for value in (*o, *u, *v)]


SHEAR_TOLERANCE_PX = 0.01
SHEAR_MARKER_DIVISIONS = 2


def perpendicular_anchoring(anchoring: Sequence[float]) -> list[float]:
    """Make an anchoring's ``u`` and ``v`` perpendicular, as near as can be."""
    values = np.asarray(anchoring, dtype=np.float64)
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
    return [round(value, 6) for value in values]


def _dot(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    """Return the dot product of two vectors."""
    return (a @ b).item()


def anchoring_pixel_map(
    source: Sequence[float],
    target: Sequence[float],
    width: int,
    height: int,
) -> np.ndarray:
    """Map an image point under one anchoring to the point under another."""
    old = np.asarray(source, dtype=np.float64)
    new = np.asarray(target, dtype=np.float64)
    new_axes = np.column_stack([new[3:6] / width, new[6:] / height])
    old_affine = np.column_stack([old[3:6] / width, old[6:] / height, old[:3] - new[:3]])
    change = np.linalg.pinv(new_axes) @ old_affine
    return np.vstack([change, [0.0, 0.0, 1.0]])


def markers_on_anchoring(
    markers: Sequence[Sequence[float]],
    exact: Sequence[float],
    anchoring: Sequence[float],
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


@dataclass(frozen=True)
class QuintRow:
    """One placed section of the QUINT files: its image copy's name and number, the file's
    ``(width, height)``, its linear map and VisuAlign's ``[x, y, nx, ny]`` markers against the
    exact anchoring."""

    filename: str
    nr: int
    size: tuple[int, int]
    pixel_to_atlas_um: np.ndarray
    markers: list[list[float]]


def job_export(
    rows: Sequence[QuintRow],
    atlas: dict[str, Any],
    *,
    name: str = "",
    write_markers: bool = False,
) -> dict[str, Any]:
    """A job's placed sections as QuickNII / VisuAlign JSON, on the atlas record *atlas*.

    Every anchoring is the section's exact one made perpendicular
    (:func:`perpendicular_anchoring`), which QuickNII and VisuAlign show as
    written. With *write_markers* (``visualign.json``) each section's
    markers carry what that drops, so the file reproduces LangSlice's
    mapping in every reader; without them (``quicknii.json``) the file
    holds the perpendicular placement only.
    """
    atlas_name = str(atlas["name"])
    resolution = [float(value) for value in atlas["resolution_um"]]
    slices: list[dict[str, Any]] = []
    for row in rows:
        exact = to_target_grid(
            anchoring_from_pixel_map(row.pixel_to_atlas_um, *row.size, atlas),
            atlas_name,
            resolution,
        )
        anchoring = perpendicular_anchoring(exact)
        markers = (
            markers_on_anchoring(row.markers, exact, anchoring, row.size) if write_markers else []
        )
        slices.append(
            {
                "filename": os.path.basename(row.filename),
                "anchoring": anchoring,
                "height": row.size[1],
                "width": row.size[0],
                "nr": row.nr,
                "markers": markers,
            }
        )
    return {
        "name": name,
        "target": quicknii_target(atlas_name),
        "aligner": f"langslice_{__version__}",
        "slices": slices,
    }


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


def write_copy(path: Path, pixels: np.ndarray) -> Path:
    """Write one PNG copy of a section image at *path*."""
    with atomic_file(path) as handle:
        Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(
            handle, format="PNG", compress_level=PNG_COMPRESSION
        )
    return path


def quint_copies(exports_dir: Path) -> list[str]:
    """The image filenames the folder's ``quicknii.json`` names."""
    try:
        document = json.loads((exports_dir / QUICKNII_FILE).read_text(encoding="utf-8"))
        return [Path(str(entry["filename"])).name for entry in document["slices"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _row(stack: Placed, number: int, record: SectionRecord) -> tuple[QuintRow, Path | None]:
    """One section's row and the image copy written for it (None when its image cannot be
    read); ``OSError`` or ``ValueError`` when its frame or deformation cannot be read."""
    frame = section_frame(stack.state, stack.workspace, record)
    warp = stack.warp(record)
    name = copy_filename(record.id, number)
    markers = [] if warp is None else residual_markers(frame, warp)
    row = QuintRow(name, number, frame.file_size, frame.pixel_to_atlas_um(), markers)
    try:
        pixels = image_plane(stack.workspace, record, PREPROCESSED)
    except (OSError, ValueError):
        logger.warning("No image copy of %s", record.id, exc_info=True)
        return row, None
    return row, write_copy(stack.out / name, pixels)


def write_quint(stack: Placed, opens: Literal["quicknii", "visualign"]) -> Written:
    """Write both QUINT files and the placed sections' image copies in the exports folder,
    removing the copies an earlier export left; ``path`` is the file *opens* names. Refused
    when no section is placed."""
    from langslice.core.pictures.layers import atlas_facts

    ids = [record.id for record in stack.state.in_order()]
    numbers = dict(zip(ids, section_numbers(ids), strict=True))
    records = placed_sections(stack.state)
    previous = quint_copies(stack.out)
    stack.out.mkdir(parents=True, exist_ok=True)
    outcomes = executor.map(
        lambda record: _gathered(stack, numbers[record.id], record), records, cost=SECTION_COST
    )
    done, skipped = split(records, outcomes)
    if not done:
        raise nothing_placed(skipped)
    rows = [row for _record, (row, _copy) in done]
    copies = [copy for _record, (_row, copy) in done if copy is not None]
    for name in set(previous) - {row.filename for row in rows}:
        stale = stack.out / name
        if stale.suffix.lower() == ".png":
            stale.unlink(missing_ok=True)
    facts = atlas_facts(stack.workspace.atlas)
    files: list[Path] = []
    for name, with_markers in ((QUICKNII_FILE, False), (VISUALIGN_FILE, True)):
        write_json_atomic(
            str(stack.out / name), job_export(rows, facts, write_markers=with_markers)
        )
        files.append(stack.out / name)
    return Written(
        path=stack.out / f"{opens}.json",
        message=f"{len(copies)} sections",
        files=[*copies, *files],
        sections=[record.id for record, _outcome in done],
        skipped=skipped,
    )


def _gathered(
    stack: Placed, number: int, record: SectionRecord
) -> tuple[QuintRow, Path | None] | Skipped:
    """:func:`_row`, or the section skipped with why."""
    try:
        return _row(stack, number, record)
    except (OSError, ValueError) as exc:
        logger.warning("Not exported: %s", record.id, exc_info=True)
        return Skipped(record.id, str(exc))
