"""A job's linear registrations as a DMC-BrainMap animal folder, its arithmetic as DMC's own."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tifffile
from PIL import Image

from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.refusal import RefusedError
from langslice.core.sections.images import PREPROCESSED, image_plane
from langslice.core.space import atlas_space_context
from langslice.core.stack.record_store import applied
from langslice.job.exports.placed import DmcFacts, Placed, Skipped, Written
from langslice.job.folder.layout import section_dirname
from langslice.runtime import executor
from langslice.runtime.files import write_json_atomic

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.runtime.files import Json

DMC_CHANNEL = "dapi"
DMC_BREGMA: dict[str, tuple[int, int, int]] = {
    "allen_mouse_10um": (540, 0, 570),
    "whs_sd_rat_39um": (371, 72, 266),
    "azba_zfish_4um": (360, 0, 335),
}
AXIS_NAMES = {"a": "ap", "p": "pa", "s": "si", "i": "is", "r": "rl", "l": "lr"}
NORMAL_AXIS = {"coronal": "ap", "horizontal": "si", "sagittal": "rl"}
MIN_PAIRS = 5
PAIR_GRIDS = (5, 9, 17)
DEPTH_GRID = 33
DECIMALS = 4
ANGLE_MARGIN = 0.01
IMAGE_SUFFIX = "_downsampled.tif"


@dataclass(frozen=True)
class DmcAxis:
    """One axis of DMC's section frame, as its ``xyz_dict`` holds it."""

    name: str
    index: int
    size: int
    resolution_um: float


@dataclass(frozen=True)
class DmcFrame:
    """DMC's frame of an atlas cut in one plane: ``x`` columns, ``y`` rows, ``z`` normal."""

    atlas: str
    plane: str
    x: DmcAxis
    y: DmcAxis
    z: DmcAxis
    z_bregma: int


def dmc_frame(
    atlas: str, orientation: str, shape: Sequence[int], resolution_um: Sequence[float], plane: str
) -> DmcFrame:
    """DMC's frame of an atlas cut in *plane*, as DMC builds it, with its bregma voxel."""
    names = [AXIS_NAMES[letter] for letter in orientation]
    if set(names) != {"ap", "si", "rl"}:
        raise ValueError(
            f"DMC-BrainMap reads only atlases whose axes run ap, si and rl; "
            f"{atlas} has {', '.join(names)}"
        )
    normal = names.index(NORMAL_AXIS[plane])
    rows, cols = (i for i in range(3) if i != normal)
    axes = [DmcAxis(names[i], i, int(shape[i]), float(resolution_um[i])) for i in range(3)]
    halves = [
        0 if name == "si" else int(int(size) / 2) for name, size in zip(names, shape, strict=True)
    ]
    bregma = DMC_BREGMA.get(atlas, (halves[0], halves[1], halves[2]))
    return DmcFrame(atlas, plane, axes[cols], axes[rows], axes[normal], bregma[normal])


@dataclass(frozen=True)
class DmcPlacement:
    """One section's registration in DMC's terms: angles and position, the whole-voxel shifts
    and centre voxel they stand for, and the dot pairs (atlas plane, resized image)."""

    x_angle_deg: float
    y_angle_deg: float
    z_mm: float
    z_voxel: int
    x_shift: int
    y_shift: int
    atlas_dots: list[list[float]]
    sample_dots: list[list[float]]


def _shift_angle(shift: int, size: int) -> float:
    """The angle whose ``int(tan(angle) * size / 2)`` is *shift*."""
    if shift == 0:
        return 0.0
    angle = round(
        math.degrees(math.atan((shift + math.copysign(ANGLE_MARGIN, shift)) / (size / 2))), 6
    )
    if int(math.tan(math.radians(angle)) * (size / 2)) != shift:
        raise ArithmeticError(f"no angle of six decimals shifts DMC's plane by {shift} voxels")
    return angle


def dmc_depth(
    z_voxel: int, x_shift: int, y_shift: int, frame: DmcFrame, xy: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """DMC's plane depth at atlas-plane pixels *xy*, before truncation."""
    grid_x, grid_y = xy
    if x_shift == 0 and y_shift == 0:
        return np.full(np.shape(grid_x), float(z_voxel))
    size_x, size_y = frame.x.size, frame.y.size
    right = (float(x_shift), 0.0, size_x - 1 - size_x / 2)
    top = (float(-y_shift), -size_y / 2, 0.0)
    normal_z = right[1] * top[2] - right[2] * top[1]
    normal_y = right[2] * top[0] - right[0] * top[2]
    normal_x = right[0] * top[1] - right[1] * top[0]
    across = -normal_y * (grid_y - size_y / 2) - normal_x * (grid_x - size_x / 2)
    return across / normal_z + z_voxel


def _sampled(
    voxels: np.ndarray, size: tuple[int, int], n: int, frame: DmcFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An *n* x *n* grid of file pixels ``[col, row]``, their DMC voxels and whether each lies on
    DMC's atlas plane (its own check)."""
    cols, rows = np.meshgrid(np.linspace(0.0, size[0] - 1.0, n), np.linspace(0.0, size[1] - 1.0, n))
    pixels = np.stack([cols.ravel(), rows.ravel()], axis=1)
    x, y, z = voxels @ np.stack([pixels[:, 0], pixels[:, 1], np.ones(len(pixels))])
    inside = (x + 0.5 >= 0) & (x + 0.5 <= frame.x.size - 1)
    inside &= (y + 0.5 >= 0) & (y + 0.5 <= frame.y.size - 1)
    return pixels, np.stack([x, y, z], axis=1), inside


def _z_voxel(points: np.ndarray, shifts: tuple[int, int], frame: DmcFrame) -> int:
    """The centre voxel whose truncated plane misses the section's voxels *points* least;
    ``ValueError`` when that plane leaves the atlas volume at a corner."""
    x_shift, y_shift = shifts
    grid = (np.floor(points[:, 0] + 0.5), np.floor(points[:, 1] + 0.5))
    depth = points[:, 2]
    middle = round(float(np.mean(depth - dmc_depth(0, x_shift, y_shift, frame, grid))))
    candidates = range(middle - 2, middle + 3)
    misses = [
        float(np.mean(np.abs(np.trunc(dmc_depth(z, x_shift, y_shift, frame, grid)) - depth)))
        for z in candidates
    ]
    z_voxel = candidates[int(np.argmin(misses))]
    far_x, far_y = frame.x.size - 1.0, frame.y.size - 1.0
    corners = (np.array([0.0, far_x, 0.0, far_x]), np.array([0.0, 0.0, far_y, far_y]))
    corner_depth = dmc_depth(z_voxel, x_shift, y_shift, frame, corners)
    if np.any(corner_depth < 0) or np.any(corner_depth >= frame.z.size):
        raise ValueError(
            "at its cutting angles the plane leaves the atlas volume at a "
            "corner of DMC-BrainMap's atlas plane, which DMC-BrainMap refuses"
        )
    return z_voxel


def dmc_placement(
    pixel_to_atlas_um: np.ndarray, file_size: tuple[int, int], frame: DmcFrame
) -> DmcPlacement:
    """A section's linear map *pixel_to_atlas_um* as DMC's plane and point pairs."""
    size = (int(file_size[0]), int(file_size[1]))
    matrix = np.asarray(pixel_to_atlas_um, dtype=np.float64)
    voxels = np.stack(
        [matrix[axis.index, [1, 0, 2]] / axis.resolution_um for axis in (frame.x, frame.y, frame.z)]
    )
    in_plane = voxels[:2, :2]
    if abs(float(np.linalg.det(in_plane))) < 1e-9:
        raise ValueError("the section's plane contains the atlas plane's normal")
    slopes = voxels[2, :2] @ np.linalg.inv(in_plane)
    x_shift = round(float(slopes[0]) * (frame.x.size / 2 - 1))
    y_shift = round(float(slopes[1]) * frame.y.size / 2)
    _pixels, points, inside = _sampled(voxels, size, DEPTH_GRID, frame)
    if not inside.any():
        raise ValueError("the section does not reach DMC's atlas plane")
    z_voxel = _z_voxel(points[inside], (x_shift, y_shift), frame)
    atlas_dots, sample_dots = _pairs(voxels, size, frame)
    resolution = frame.z.resolution_um
    z_mm = round((frame.z_bregma - z_voxel) * resolution / 1000.0, dmc_decimals(resolution))
    return DmcPlacement(
        _shift_angle(x_shift, frame.x.size),
        _shift_angle(y_shift, frame.y.size),
        0.0 if z_mm == 0 else z_mm,
        z_voxel,
        x_shift,
        y_shift,
        atlas_dots,
        sample_dots,
    )


def _pairs(
    voxels: np.ndarray, size: tuple[int, int], frame: DmcFrame
) -> tuple[list[list[float]], list[list[float]]]:
    """Point pairs (atlas plane, resized image) of the linear map, on the first grid of
    :data:`PAIR_GRIDS` with enough points not on one line."""
    scale = np.array(
        [(frame.x.size - 1) / max(size[0] - 1, 1), (frame.y.size - 1) / max(size[1] - 1, 1)]
    )
    for n in PAIR_GRIDS:
        pixels, points, inside = _sampled(voxels, size, n, frame)
        on = pixels[inside]
        if (
            len(on) < MIN_PAIRS
            or np.linalg.matrix_rank(np.column_stack([on, np.ones(len(on))])) < 3
        ):
            continue
        atlas = np.round(points[inside, :2] + 0.5, DECIMALS)
        sample = np.round(on * scale + 0.5, DECIMALS)
        return atlas.tolist(), sample.tolist()
    raise ValueError(
        f"fewer than {MIN_PAIRS} points of the section fall on DMC-BrainMap's atlas plane"
    )


def dmc_decimals(resolution_um: float) -> int:
    """The decimals DMC writes a millimetre position with."""
    step = resolution_um / 1000.0
    decimals = 2
    while abs(round(step, decimals) - step) >= 0.01 * step:
        decimals += 1
    return decimals


def natural_key(name: str) -> tuple[str | int, ...]:
    """A filename's natural sort key, as ``natsort.natsorted`` orders: text and digit runs in
    turn, the digits as numbers."""
    return tuple(int(part) if i % 2 else part for i, part in enumerate(re.split(r"(\d+)", name)))


@dataclass(frozen=True)
class _Row:
    """One section's image file and registration, or why it has none."""

    section: str
    filename: str
    image: np.ndarray | None
    placement: DmcPlacement | None
    reason: str


def _row(stack: Placed, frame: DmcFrame, section: SectionRecord) -> _Row:
    """A section's image resized to DMC's atlas plane and its registration, or why not."""
    state, workspace = stack.state, stack.workspace
    filename = section_dirname(section.id, [other.id for other in state.slices]) + IMAGE_SUFFIX
    try:
        plane = image_plane(workspace, section, PREPROCESSED)
    except (OSError, ValueError) as error:
        return _Row(section.id, filename, None, None, f"image not written: {error}")
    size = (frame.x.size, frame.y.size)
    image = np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.BILINEAR), np.uint8)
    problem = placement_problem(section)
    if problem is not None:
        return _Row(section.id, filename, image, None, problem)
    try:
        linear = section_frame(state, workspace, section)
        placement = dmc_placement(linear.pixel_to_atlas_um(), linear.file_size, frame)
    except (OSError, ValueError) as error:
        return _Row(section.id, filename, image, None, str(error))
    return _Row(section.id, filename, image, placement, "")


def write_dmc_brainmap(stack: Placed) -> Written:
    """Write ``exports/dmc_brainmap/<animal>/``: each section's image resized to DMC's atlas
    plane in ``sharpy_track/dapi/`` and its linear registration in that folder's
    ``registration.json``. Refused for an atlas whose axes DMC cannot read."""
    state, workspace = stack.state, stack.workspace
    context = atlas_space_context(workspace.atlas)
    try:
        frame = dmc_frame(
            context.atlas_name,
            context.orientation,
            context.shape,
            context.resolution_um,
            state.plane,
        )
    except ValueError as error:
        raise RefusedError(str(error)) from error
    animal = Path(workspace.image_folder).name or "animal"
    folder = stack.out / "dmc_brainmap" / animal
    channel_folder = folder / "sharpy_track" / DMC_CHANNEL
    rows = executor.parallel_map(
        lambda record: _row(stack, frame, record), state.in_order(), cost=executor.Cost(cpu=0)
    )
    names = sorted([row.filename for row in rows if row.image is not None], key=natural_key)
    channel_folder.mkdir(parents=True, exist_ok=True)
    for path in channel_folder.glob("*.tif"):
        if path.name not in names:
            path.unlink()
    registration: dict[str, dict[str, Json]] = {
        "atlasLocation": {},
        "atlasDots": {},
        "sampleDots": {},
        "imgName": {},
    }
    for row in rows:
        if row.image is None:
            continue
        tifffile.imwrite(channel_folder / row.filename, row.image)
        key = str(names.index(row.filename))
        registration["imgName"][key] = row.filename
        if row.placement is not None:
            held = row.placement
            registration["atlasLocation"][key] = [held.x_angle_deg, held.y_angle_deg, held.z_mm]
            registration["atlasDots"][key] = held.atlas_dots
            registration["sampleDots"][key] = held.sample_dots
    write_json_atomic(str(channel_folder / "registration.json"), registration, indent=None)
    xyz = {
        key: [axis.name, axis.size, axis.resolution_um]
        for key, axis in zip("xyz", (frame.x, frame.y, frame.z), strict=True)
    }
    params = {
        "general": {"animal_id": folder.name, "chans_imaged": [DMC_CHANNEL]},
        "atlas_info": {
            "atlas": frame.atlas,
            "orientation": frame.plane,
            "resolution": [frame.x.size, frame.y.size],
            "xyz_dict": xyz,
        },
    }
    write_json_atomic(str(folder / "params.json"), params)
    registered = [row.section for row in rows if row.placement is not None]
    warped = [section.id for section in state.in_order() if applied(state, section) is not None]
    return Written(
        path=folder,
        message=f"{len(registered)} sections",
        files=[
            folder / "params.json",
            *(channel_folder / name for name in names),
            channel_folder / "registration.json",
        ],
        sections=registered,
        skipped=[Skipped(row.section, row.reason) for row in rows if row.reason],
        facts=DmcFacts(warps_left_out=warped),
    )
