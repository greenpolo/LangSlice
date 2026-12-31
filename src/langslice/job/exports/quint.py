"""A job's registrations as QUINT JSON (QuickNII, VisuAlign, PyNutil), and back: the anchoring
``[ox, oy, oz, ux, uy, uz, vx, vy, vz]`` maps an image into the atlas volume."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import numpy.typing as npt
from brainglobe_space import AnatomicalSpace
from PIL import Image

from langslice import __version__
from langslice.core.atlas.images import AUGMENTED_AP_OFFSET_MM, AUGMENTED_ATLAS
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.maps.section_maps import section_frame
from langslice.core.sections.images import PREPROCESSED, image_plane
from langslice.core.space import AtlasFacts, atlas_facts
from langslice.job.exports.placed import (
    Placed,
    Skipped,
    Written,
    nothing_placed,
    placed_records,
    split,
)
from langslice.runtime import executor
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord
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
MARKER_DIVISIONS = 36
MARKER_MIN_SPACING_PX = 32
MARKER_JITTER = 0.2
MARKER_SEED = 0
MARKER_MARGIN_PX = 1.0


def _on_allen_grid(atlas: AtlasFacts) -> tuple[AtlasFacts, np.ndarray]:
    """The Allen 25 um atlas and shift for the augmented atlas, else the atlas itself."""
    shift = np.zeros(3)
    if atlas.name != AUGMENTED_ATLAS:
        return atlas, shift
    if atlas.orientation != "asr":
        raise ValueError(f"{AUGMENTED_ATLAS}: expected orientation asr, got {atlas.orientation}")
    shift[0] = AUGMENTED_AP_OFFSET_MM * 1000.0
    return replace(atlas, name="allen_mouse_25um", shape=_CCFV3_25UM_SHAPE), shift


def quicknii_target(atlas_name: str) -> str:
    """The QuickNII ``.cutlas`` target a BrainGlobe atlas is exported to."""
    if atlas_name in _KNOWN_TARGETS:
        return _KNOWN_TARGETS[atlas_name]
    return f"{atlas_name}.cutlas"


def to_target_grid(anchoring: list[float], atlas: AtlasFacts) -> list[float]:
    """*anchoring* in the atlas's voxel space, in its QuickNII target's voxel space."""
    target = _TARGET_RESOLUTION_UM.get(quicknii_target(atlas.name))
    sizes = set(atlas.resolution_um)
    if target is None or sizes == {target}:
        return anchoring
    if len(sizes) != 1:
        raise ValueError(f"{atlas.name}: anisotropic voxels cannot be exported to its target")
    factor = sizes.pop() / target
    return [round(float(value) * factor, 6) for value in anchoring]


QUICKNII_ORIGIN = "lpi"
VOXEL_EDGE_TO_CENTRE = 0.5

_AXIS_OF_LETTER = {"a": "ap", "p": "ap", "s": "dv", "i": "dv", "l": "ml", "r": "ml"}


def _quicknii_spaces(atlas: AtlasFacts) -> tuple[AnatomicalSpace, AnatomicalSpace]:
    index = {_AXIS_OF_LETTER[letter]: axis for axis, letter in enumerate(atlas.orientation)}
    quicknii_shape = tuple(atlas.shape[index[name]] for name in ("ml", "ap", "dv"))
    return (
        AnatomicalSpace(atlas.orientation, shape=atlas.shape),
        AnatomicalSpace(QUICKNII_ORIGIN, shape=quicknii_shape),
    )


def atlas_um_to_quicknii_points(points_um: npt.ArrayLike, atlas: AtlasFacts) -> np.ndarray:
    """BrainGlobe atlas micrometres (``(n, 3)``) as QuickNII voxel coordinates."""
    atlas, shift = _on_allen_grid(atlas)
    bg_space, quicknii_space = _quicknii_spaces(atlas)
    resolution = np.asarray(atlas.resolution_um, dtype=np.float64)
    edges = (np.asarray(points_um, dtype=np.float64).reshape(-1, 3) - shift) / resolution
    edges = edges + VOXEL_EDGE_TO_CENTRE
    return np.asarray(bg_space.map_points_to(quicknii_space, edges), dtype=np.float64)


def quicknii_points_to_atlas_um(points: npt.ArrayLike, atlas: AtlasFacts) -> np.ndarray:
    """The inverse of :func:`atlas_um_to_quicknii_points`."""
    atlas, shift = _on_allen_grid(atlas)
    bg_space, quicknii_space = _quicknii_spaces(atlas)
    forward = np.asarray(bg_space.transformation_matrix_to(quicknii_space), dtype=np.float64)
    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    homogeneous = np.column_stack([values, np.ones(len(values))])
    edges = (np.linalg.inv(forward) @ homogeneous.T).T[:, :3]
    resolution = np.asarray(atlas.resolution_um, dtype=np.float64)
    return (edges - VOXEL_EDGE_TO_CENTRE) * resolution + shift


def from_target_grid(anchoring: Sequence[float], atlas: AtlasFacts) -> list[float]:
    """The inverse of :func:`to_target_grid`, not rounded."""
    target = _TARGET_RESOLUTION_UM.get(quicknii_target(atlas.name))
    sizes = set(atlas.resolution_um)
    values = [float(value) for value in anchoring]
    if target is None or sizes == {target}:
        return values
    if len(sizes) != 1:
        raise ValueError(f"{atlas.name}: anisotropic voxels cannot be read from its target")
    factor = target / sizes.pop()
    return [value * factor for value in values]


def anchoring_from_pixel_map(
    pixel_to_atlas_um: npt.ArrayLike, width: int, height: int, atlas: AtlasFacts
) -> list[float]:
    """The anchoring of an image whose pixel ``[row, col, 1]`` maps by *pixel_to_atlas_um*;
    QuickNII measures from the image's top left corner: ``atlas = o + u * x/W + v * y/H``."""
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
    rows: Sequence[QuintRow], atlas: AtlasFacts, *, write_markers: bool = False
) -> dict[str, Any]:
    """The sections as QUINT JSON: each anchoring the exact one made perpendicular (as
    QuickNII and VisuAlign show it); with *write_markers* (``visualign.json``) markers carry
    what that drops, so the file reproduces LangSlice's map."""
    slices: list[dict[str, Any]] = []
    for row in rows:
        exact = to_target_grid(
            anchoring_from_pixel_map(row.pixel_to_atlas_um, *row.size, atlas), atlas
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
        "name": "",
        "target": quicknii_target(atlas.name),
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


def _row(
    stack: Placed, number: int, record: SectionRecord
) -> tuple[QuintRow, Path | None] | Skipped:
    """One section's row and its image copy (None when its image cannot be read), or the
    section skipped when its frame or deformation cannot be read."""
    try:
        frame = section_frame(stack.state, stack.workspace, record)
        warp = stack.warp(record)
        markers = [] if warp is None else residual_markers(frame, warp)
    except (OSError, ValueError) as exc:
        logger.warning("Not exported: %s", record.id, exc_info=True)
        return Skipped(record.id, str(exc))
    name = copy_filename(record.id, number)
    row = QuintRow(name, number, frame.file_size, frame.pixel_to_atlas_um(), markers)
    try:
        pixels = image_plane(stack.workspace, record, PREPROCESSED)
    except (OSError, ValueError):
        logger.warning("No image copy of %s", record.id, exc_info=True)
        return row, None
    return row, write_copy(stack.out / name, pixels)


def write_quint(stack: Placed, opens: Literal["quicknii", "visualign"]) -> Written:
    """Write both QUINT files and the placed sections' image copies, removing the copies an
    earlier export left; ``path`` is the file *opens* names. Refused when none is placed."""
    ids = [record.id for record in stack.state.in_order()]
    numbers = dict(zip(ids, section_numbers(ids), strict=True))
    records, _unplaced = placed_records(stack, refuse=False)
    previous = quint_copies(stack.out)
    stack.out.mkdir(parents=True, exist_ok=True)
    outcomes = executor.map(
        lambda record: _row(stack, numbers[record.id], record), records, cost=SECTION_COST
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


def marker_grid(
    size: tuple[int, int], *, divisions: int = MARKER_DIVISIONS
) -> tuple[np.ndarray, np.ndarray]:
    """VisuAlign markers' section points over an image of *size* ``(width, height)``: flat
    ``x``, ``y`` from the top left corner, *divisions* steps along the long edge from
    :data:`MARKER_MARGIN_PX` outside it, each point moved up to :data:`MARKER_JITTER` of a step
    (the same every call), the outline's only along it."""
    width, height = (float(value) for value in size)
    margin = MARKER_MARGIN_PX
    long_edge = max(width, height) + 2.0 * margin
    step = max(MARKER_MIN_SPACING_PX, long_edge / max(1, divisions))
    columns = max(2, round((width + 2.0 * margin) / step) + 1)
    rows = max(2, round((height + 2.0 * margin) / step) + 1)
    xs = np.linspace(-margin, width + margin, columns)
    ys = np.linspace(-margin, height + margin, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)

    generator = np.random.default_rng(MARKER_SEED)
    limit = MARKER_JITTER
    step_x = (width + 2.0 * margin) / (columns - 1)
    step_y = (height + 2.0 * margin) / (rows - 1)
    shift_x = generator.uniform(-limit, limit, size=(rows, columns)) * step_x
    shift_y = generator.uniform(-limit, limit, size=(rows, columns)) * step_y
    shift_x[:, [0, -1]] = 0.0
    shift_y[[0, -1], :] = 0.0
    return (grid_x + shift_x).ravel(), (grid_y + shift_y).ravel()


def residual_markers(frame: SectionFrame, warp: DeformableRecord) -> list[list[float]]:
    """VisuAlign's ``[x, y, nx, ny]`` markers of *warp* at :func:`marker_grid`'s points, file
    pixels from the top left corner: the section point ``(nx, ny)`` is where the linearly
    placed plane's ``(x, y)`` goes; ``ValueError`` when a marker is not finite."""
    grid_x, grid_y = marker_grid(frame.file_size)
    to_file = AffineTransform(frame.grid().affine)
    native = (frame.to_native(warp, with_inverse=False) @ to_file).transform_points(
        np.column_stack([grid_x, grid_y]) - 0.5
    )
    linear = (frame.to_native() @ to_file).inverse().transform_points(native)
    markers = np.column_stack([linear + 0.5, grid_x, grid_y])
    if not np.isfinite(markers).all():
        raise ValueError(f"{frame.section_id}: the residual markers are not finite")
    return cast("list[list[float]]", markers.tolist())
