"""A job's registrations as an ABBA project file (``.abba``)."""

from __future__ import annotations

import contextlib
import contextvars
import io
import json
import logging
import math
import statistics
import time
import zipfile
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, cast
from xml.sax.saxutils import escape

import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image

from langslice.core.geometry.affine import pixel_center_map
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.core.jsonable import Json, JsonObject
from langslice.core.maps.section_maps import SWAP, placement_problem, section_frame
from langslice.core.maps.tps_landmarks import (
    Accuracy,
    BoolArray,
    FloatArray,
    Pairs,
    Samples,
    Spacing,
    accuracy,
    determinants,
    folded_at,
    pairs_at,
    pullback,
    refine,
)
from langslice.core.maps.tps_landmarks import Placed as PlacedPairs
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.record_store import applied
from langslice.job.exports.exporter import ExportGroup, Placed, Written, nothing_placed
from langslice.runtime import executor
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)

MAX_POINTS = 33 * 33
START_POINTS = 17 * 17
SMALL_START_POINTS = 9 * 9
START_MARGIN = 0.05
FRAME_SIDE = 9
SEARCH_SIDE = 320
MIN_GAP_STEPS = 1.5
BATCH_GAP_STEPS = 8.0
GRID_SIDES = (33, 25, 17, 9)
MIN_POINTS = 16
MIN_GRID_SIDE = 4
TOLERANCE_MM = 0.005
SCREEN_SIDE = 65
MIN_REGION_FRACTION = 0.01
FIT_COST = executor.ONE_CORE
READ_COST = executor.Cost(cpu=0)


@dataclass(frozen=True)
class WarpLandmarks:
    """A deformation's landmark pairs for ABBA, with the spline's accuracy and placement details."""

    source_mm: FloatArray
    target_mm: FloatArray
    placement: str
    region: str
    accuracy: Accuracy
    tolerance_mm: float
    min_exact_jacobian: float
    rounds: int
    dropped: int


@dataclass(frozen=True)
class _WorldMap:
    """The deformation as world-millimetre pairs of snapshot file points."""

    frame: SectionFrame
    record: DeformableRecord
    file_to_world: FloatArray
    native_to_world: FloatArray

    def pairs(self, points_px: FloatArray) -> tuple[FloatArray, FloatArray]:
        native = self.warped_native(points_px)
        before = _apply(self.file_to_world, points_px)
        return before, _apply(self.native_to_world, native)

    @cached_property
    def file_to_native(self) -> Transform:
        """File pixels to native atlas-plane pixels through the deformation, built once: building
        it converts the record's fields, which every one of a section's samples would repeat."""
        return self.frame.to_native(self.record, with_inverse=False) @ AffineTransform(
            self.frame.grid().affine
        )

    def warped_native(self, points_px: FloatArray) -> FloatArray:
        return self.file_to_native.transform_points(points_px)

    def stretch(self, points_px: FloatArray) -> FloatArray:
        """Differentiate the deformation's target by its source (central differences)."""
        epsilon = _half_cell_px(self.frame, self.record)
        source_columns: list[FloatArray] = []
        target_columns: list[FloatArray] = []
        for axis in _steps(epsilon):
            source_ahead, target_ahead = self.pairs(points_px + axis)
            source_behind, target_behind = self.pairs(points_px - axis)
            source_columns.append(source_ahead - source_behind)
            target_columns.append(target_ahead - target_behind)
        per_source = np.linalg.inv(np.stack(source_columns, axis=2))
        return np.stack(target_columns, axis=2) @ per_source

    def in_overlap(self, points_px: FloatArray) -> BoolArray:
        """Mark the points inside the record's footprint or carried into the atlas brain."""
        footprint = np.asarray(self.record.footprint, dtype=bool)
        fixed_size = (footprint.shape[1], footprint.shape[0])
        to_px = 1.0 / self.frame.spacing_mm
        to_footprint = (
            pixel_center_map(self.frame.fixed_size, fixed_size)
            @ np.diag([to_px, to_px, 1.0])
            @ self.frame.grid().affine
        )
        on_fit = _apply(to_footprint, points_px)
        pixel = np.rint(on_fit).astype(np.int64)
        column, row = pixel[:, 0], pixel[:, 1]
        inside = cast(
            "BoolArray",
            (column >= 0) & (column < fixed_size[0]) & (row >= 0),
        )
        inside &= cast("BoolArray", row < fixed_size[1])
        on_footprint = np.zeros(len(points_px), dtype=bool)
        on_footprint[inside] = footprint[row[inside], column[inside]]

        native = self.warped_native(points_px)
        labels = cast("NDArray[np.uint32]", self.frame.plane.values(native, order=0, fill=0))
        in_brain = cast("BoolArray", labels.reshape(-1) != 0)
        return on_footprint | in_brain


@dataclass(frozen=True)
class Budget:
    """How many pairs a placement may use, with its start grids and even fallback grids."""

    max_points: int
    start_points: int
    small_start_points: int
    frame_side: int
    grid_sides: tuple[int, ...]


def budget(*, max_points: int = MAX_POINTS) -> Budget:
    """Size a placement's starts for at most *max_points* pairs; ValueError outside the limits."""
    if not MIN_POINTS <= max_points <= MAX_POINTS:
        raise ValueError(f"A warp takes {MIN_POINTS} to {MAX_POINTS} landmark pairs")
    share = max_points / MAX_POINTS
    sides = tuple(side for side in GRID_SIDES if side * side <= max_points)
    return Budget(
        max_points=max_points,
        start_points=max(9, round(START_POINTS * share)),
        small_start_points=max(9, round(SMALL_START_POINTS * share)),
        frame_side=max(2, round(FRAME_SIDE * math.sqrt(share))),
        grid_sides=sides or (MIN_GRID_SIDE,),
    )


def world_landmarks(
    frame: SectionFrame,
    record: DeformableRecord,
    file_to_world: FloatArray,
    native_to_world: FloatArray,
    *,
    tolerance_mm: float = TOLERANCE_MM,
    max_points: int = MAX_POINTS,
) -> WarpLandmarks:
    """Place a warp step's landmark pairs in any ABBA world frame."""
    if not np.isfinite(tolerance_mm) or tolerance_mm <= 0:
        raise ValueError("Export tolerance must be positive and finite")
    sizes = budget(max_points=max_points)
    exact = _WorldMap(
        frame,
        record,
        np.asarray(file_to_world, dtype=np.float64),
        np.asarray(native_to_world, dtype=np.float64),
    )

    step_px = max(frame.file_size) / SEARCH_SIDE
    search, region = _samples(exact, step_px, step_px)
    probes, _ = _samples(exact, 2.0 * step_px, step_px, region=region)
    spacing = Spacing(
        min_gap_px=MIN_GAP_STEPS * step_px,
        batch_gap_px=BATCH_GAP_STEPS * step_px,
        step_px=step_px,
    )

    adaptive = _adaptive(exact, search, spacing, tolerance_mm, sizes)
    if adaptive is not None:
        pairs, placement = adaptive.pairs, "adaptive"
        rounds, dropped = adaptive.rounds, adaptive.dropped
    else:
        pairs, placement = _even_grid(exact, search, sizes), "grid"
        rounds = dropped = 0

    kernel = pullback(pairs.source_mm, pairs.target_mm)
    landmarks = WarpLandmarks(
        source_mm=pairs.source_mm,
        target_mm=pairs.target_mm,
        placement=placement,
        region=region,
        accuracy=accuracy(kernel, probes),
        tolerance_mm=float(tolerance_mm),
        min_exact_jacobian=_exact_jacobian(exact),
        rounds=rounds,
        dropped=dropped,
    )

    atlas = landmarks.accuracy.atlas
    logger.info(
        "ABBA warp of %s: %d pairs (%s, %d rounds, %d dropped for folds); "
        "over the %s the spline is %.1f um from the deformation at the "
        "median, %.1f um at 99%% and %.1f um at most (%d held-out points)",
        frame.section_id,
        len(pairs.source_mm),
        placement,
        rounds,
        dropped,
        region,
        atlas.median_mm * 1000,
        atlas.p99_mm * 1000,
        atlas.max_mm * 1000,
        landmarks.accuracy.probes,
    )
    return landmarks


def _apply(matrix: FloatArray, points: FloatArray) -> FloatArray:
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _lattice(size: tuple[int, int], step_px: float, first_px: float) -> FloatArray:
    """Lay a square lattice of file points over the snapshot."""
    xs = np.arange(-0.5 + first_px, size[0] - 0.5, step_px)
    ys = np.arange(-0.5 + first_px, size[1] - 0.5, step_px)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack((grid_x.ravel(), grid_y.ravel())).astype(np.float64)


def _samples(
    exact: _WorldMap,
    step_px: float,
    first_px: float,
    *,
    region: str | None = None,
) -> tuple[Samples, str]:
    """Sample the deformation on a lattice and mark the region."""
    points = _lattice(exact.frame.file_size, step_px, first_px)
    source, target = exact.pairs(points)
    overlap = exact.in_overlap(points)
    if region is None:
        enough = float(np.mean(overlap)) >= MIN_REGION_FRACTION
        region = "atlas overlap" if enough else "whole snapshot"
    inside = overlap
    if region != "atlas overlap":
        inside = np.ones(len(points), dtype=bool)
    stretch = exact.stretch(points)
    return Samples(points, source, target, inside, stretch), region


def _adaptive(
    exact: _WorldMap,
    search: Samples,
    spacing: Spacing,
    tolerance_mm: float,
    sizes: Budget,
) -> PlacedPairs | None:
    """Place pairs greedily from the first start that does not fold."""
    for count in (sizes.start_points, sizes.small_start_points):
        start = _start(exact.frame.file_size, search, count, sizes.frame_side)
        adaptive = refine(
            pairs_at(exact, start),
            exact,
            search,
            spacing,
            budget=sizes.max_points,
            tolerance_mm=tolerance_mm,
        )
        if adaptive is not None:
            return adaptive
    return None


def _start(size: tuple[int, int], search: Samples, count: int, frame_side: int) -> FloatArray:
    """Lay the start's file points."""
    inside = search.points_px[search.in_region]
    x_low, x_high = _padded(inside[:, 0], size[0])
    y_low, y_high = _padded(inside[:, 1], size[1])

    width, height = x_high - x_low, y_high - y_low
    columns = max(2, round(math.sqrt(count * width / height)))
    rows = max(2, round(count / columns))
    box = _even((x_low, x_high), (y_low, y_high), columns, rows)

    spacing = max(width / (columns - 1), height / (rows - 1))
    frame = _even(*_snapshot(size), frame_side, frame_side)
    outside_x = np.maximum(x_low - frame[:, 0], frame[:, 0] - x_high)
    outside_y = np.maximum(y_low - frame[:, 1], frame[:, 1] - y_high)
    away = np.maximum(outside_x, outside_y) > spacing
    return np.vstack((box, frame[away]))


def _padded(values: FloatArray, length: int) -> tuple[float, float]:
    """Find the span of *values* widened by the start margin."""
    low, high = float(np.min(values)), float(np.max(values))
    margin = START_MARGIN * (high - low)
    return max(low - margin, -0.5), min(high + margin, length - 0.5)


def _snapshot(
    size: tuple[int, int],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Give the snapshot's span in x and in y, pixel edge to pixel edge."""
    return (-0.5, size[0] - 0.5), (-0.5, size[1] - 0.5)


def _even(
    x_span: tuple[float, float],
    y_span: tuple[float, float],
    columns: int,
    rows: int,
) -> FloatArray:
    """Lay an even grid of *columns* by *rows* over two spans."""
    grid_x, grid_y = np.meshgrid(
        np.linspace(x_span[0], x_span[1], columns),
        np.linspace(y_span[0], y_span[1], rows),
    )
    return np.column_stack((grid_x.ravel(), grid_y.ravel())).astype(np.float64)


def _even_grid(exact: _WorldMap, search: Samples, sizes: Budget) -> Pairs:
    """Find the largest even snapshot grid whose spline does not fold."""
    snapshot = _snapshot(exact.frame.file_size)
    sides = sizes.grid_sides
    for side in sides:
        grid = pairs_at(exact, _even(*snapshot, side, side))
        try:
            kernel = pullback(grid.source_mm, grid.target_mm)
        except ValueError:
            continue
        if not np.any(folded_at(kernel, search.target_mm)):
            return grid
    raise ValueError(
        "the deformation's thin-plate spline folds at every start and "
        f"every grid up to {sides[0]}x{sides[0]} points"
    )


def _exact_jacobian(exact: _WorldMap) -> float:
    """Find the deformation's smallest Jacobian on a snapshot screen."""
    frame = exact.frame
    screen = _even(*_snapshot(frame.file_size), SCREEN_SIDE, SCREEN_SIDE)
    epsilon = _half_cell_px(frame, exact.record)
    file_to_native = np.asarray(frame.file_to_native(), dtype=np.float64)
    to_linear = np.linalg.inv(file_to_native).astype(np.float64)

    columns: list[FloatArray] = []
    for axis in _steps(epsilon):
        ahead = _apply(to_linear, exact.warped_native(screen + axis))
        behind = _apply(to_linear, exact.warped_native(screen - axis))
        columns.append((ahead - behind) / (2.0 * epsilon))
    determinant = determinants(np.stack(columns, axis=2))
    if not np.isfinite(determinant).all():
        return float("nan")
    return float(np.min(determinant))


def _half_cell_px(frame: SectionFrame, record: DeformableRecord) -> float:
    """Give a finite-difference step: a quarter of a fixed image grid pixel."""
    fit_px = frame.file_size[0] / max(1, record.section_size[0])
    return 0.25 * max(float(fit_px), 1e-3)


def _steps(epsilon: float) -> tuple[FloatArray, FloatArray]:
    """Give the steps of *epsilon* along x and along y."""
    return np.array([epsilon, 0.0]), np.array([0.0, epsilon])


CENTRE_MM = (5.69, 4.0)
AXIS_OFFSET_MM = 0.985
LOCATION_TO_ATLAS_Z_MM = 0.99
ABBA_ATLASES = frozenset(
    {
        "allen_mouse_10um",
        "allen_mouse_25um",
        "allen_mouse_50um",
        "allen_mouse_100um",
    }
)
ABBA_ORIENTATIONS = frozenset({"asr"})
ABBA_PLANES = frozenset({"coronal"})
PLANE_TOLERANCE_MM = 1e-4
MM_PER_UM = 1e-3


def reslice_matrix(rotation_x: float, rotation_y: float) -> np.ndarray:
    """Build ABBA's linear map from atlas (ML, DV, AP) mm to world mm."""
    tan_x, tan_y = math.tan(rotation_x), math.tan(rotation_y)
    cos_x, cos_y = math.cos(rotation_x), math.cos(rotation_y)
    return np.array(
        [
            [1.0 / cos_y, -tan_x * tan_y, 0.0],
            [0.0, 1.0 / cos_x, 0.0],
            [tan_y, -tan_x / cos_y, 1.0],
        ],
        dtype=np.float64,
    )


def rotations(pitch_deg: float, yaw_deg: float) -> tuple[float, float]:
    """Convert LangSlice's cutting angles in degrees to ABBA's slicing rotations in radians."""
    return -math.radians(pitch_deg), -math.radians(yaw_deg)


def atlas_um_to_world(rotation_x: float, rotation_y: float) -> np.ndarray:
    """Build the map from BrainGlobe ``asr`` micrometres to ABBA's world."""
    reorder = np.zeros((3, 3))
    reorder[0, 2] = reorder[1, 1] = reorder[2, 0] = MM_PER_UM
    matrix = reslice_matrix(rotation_x, rotation_y)
    centre = np.array([*CENTRE_MM, 0.0])
    result = np.zeros((3, 4))
    result[:, :3] = matrix @ reorder
    result[:, 3] = -matrix @ centre + np.array([0.0, 0.0, AXIS_OFFSET_MM])
    return result


@dataclass(frozen=True)
class AbbaPlacement:
    """One section's linear placement: slicing-axis position, source and file maps to world."""

    location_mm: float
    affine_mm: np.ndarray
    file_to_world: np.ndarray
    native_to_world: np.ndarray
    voxel_mm: float


def check_atlas(name: str, orientation: str, plane: str) -> None:
    """Refuse an atlas or plane ABBA's frame here does not hold."""
    if name not in ABBA_ATLASES or orientation not in ABBA_ORIENTATIONS:
        raise ValueError(f"ABBA's Allen CCFv3 atlas cannot hold a registration to {name}")
    if plane not in ABBA_PLANES:
        raise ValueError(f"ABBA opens coronal sections only, not {plane}")


def _planar(matrix: np.ndarray) -> np.ndarray:
    """Keep the x and y rows of a 3x3 world map, as a 2-D affine."""
    return np.vstack([matrix[:2], [0.0, 0.0, 1.0]])


def abba_placement(frame: SectionFrame, rotation_x: float, rotation_y: float) -> AbbaPlacement:
    """Carry a section's linear placement into ABBA's world."""
    facts = cast("dict[str, object]", frame.atlas)
    check_atlas(
        str(facts.get("name", "")),
        str(facts.get("orientation", "")),
        frame.placement.slicing_plane,
    )
    to_world = atlas_um_to_world(rotation_x, rotation_y)
    native_to_um = np.asarray(frame.native_to_um, dtype=np.float64) @ SWAP
    native_world = to_world[:, :3] @ native_to_um
    native_world[:, 2] += to_world[:, 3]
    file_to_native = np.asarray(frame.file_to_native(), dtype=np.float64)
    file_world = native_world @ file_to_native

    width, height = frame.file_size
    corners = np.array(
        [
            [-0.5, -0.5, 1.0],
            [width - 0.5, -0.5, 1.0],
            [-0.5, height - 0.5, 1.0],
            [width - 0.5, height - 0.5, 1.0],
        ]
    )
    depth = cast("FloatArray", corners @ file_world[2])
    spread = float(np.ptp(depth))
    if spread > PLANE_TOLERANCE_MM:
        raise ValueError(
            "the section is not cut at the stack's cutting angles in ABBA "
            f"(its depth changes by {spread * 1000:.2f} um)"
        )
    voxel = float(frame.file_um_per_px) * MM_PER_UM
    if not math.isfinite(voxel) or voxel <= 0:
        raise ValueError("the section has no pixel size")
    source_to_file = np.array(
        [
            [1.0 / voxel, 0.0, (width - 1) / 2.0],
            [0.0, 1.0 / voxel, (height - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    file_to_world = _planar(file_world)
    return AbbaPlacement(
        location_mm=float(np.mean(depth)),
        affine_mm=file_to_world @ source_to_file,
        file_to_world=file_to_world,
        native_to_world=_planar(native_world),
        voxel_mm=voxel,
    )


ABBA_VERSION = "0.25.0"
DATASET_FILE = "_bdvdataset_0.xml"
CHANNEL_COLORS = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 0),
)
GRAY = (255, 255, 255)
WARP_HALF_DEPTH_MM = 0.5
WARP_REACH_MM = 50.0
RGB_MODES = {"RGB": 3, "RGBA": 4, "P": 3, "CMYK": 4, "YCbCr": 3}
IDENTITY_3D = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
CONVERTER = "class net.imglib2.display.RealARGBColorConverterFactory$Imp"
SOURCE_CLASS = "bdv.SpimSource"


@dataclass(frozen=True)
class AbbaWarp:
    """One section's warp step: landmark pairs in world millimetres."""

    source_mm: np.ndarray
    target_mm: np.ndarray
    parameters: dict[str, str]


@dataclass(frozen=True)
class AbbaSlice:
    """One section as ABBA opens it: file, channels, voxel size, placement and warp pairs."""

    path: Path
    size: tuple[int, int]
    channels: int
    rgb: bool
    voxel_mm: float
    location_mm: float
    atlas_z_mm: float
    affine_mm: np.ndarray
    warp: AbbaWarp | None = None


def _number(value: float) -> str:
    return repr(float(value))


def _color(item: AbbaSlice, channel: int) -> tuple[int, int, int]:
    """Return a channel's display colour."""
    if item.channels == 1:
        return GRAY
    return CHANNEL_COLORS[channel % len(CHANNEL_COLORS)]


def _opener(item: AbbaSlice) -> JsonObject:
    """Describe how Bio-Formats opens one section's file."""
    opener: JsonObject = {
        "opt": "",
        "unit": "MILLIMETER",
        "nReader": 10,
        "defaultBlockSize": True,
        "blockSize": [512, 512, 1],
        "splitRGB": item.rgb,
        "to16bits": False,
        "autoPyramidize": True,
        "type": "BIOFORMATS",
        "location": str(item.path),
        "id": 0,
        "nChannels": item.channels,
    }
    return opener


def _setup(setup: int, index: int, item: AbbaSlice, channel: int) -> str:
    """Write one channel's view setup."""
    voxel = _number(item.voxel_mm)
    name = escape(f"{item.path.name}-ch_{channel}")
    return f"""      <ViewSetup>
        <id>{setup}</id>
        <name>{name}</name>
        <size>{item.size[0]} {item.size[1]} 1</size>
        <voxelSize>
          <unit>mm</unit>
          <size>{voxel} {voxel} 1.0</size>
        </voxelSize>
        <attributes>
          <filename>{index}</filename>
          <seriesindex>0</seriesindex>
          <illumination>0</illumination>
          <imagename>{index}</imagename>
          <channel>{channel}</channel>
          <tile>{setup}</tile>
          <angle>0</angle>
          <displaysettings>{setup}</displaysettings>
        </attributes>
      </ViewSetup>"""


def _registration(setup: int, item: AbbaSlice) -> str:
    """Write one channel's view transform, a bare voxel scale."""
    voxel = _number(item.voxel_mm)
    matrix = f"{voxel} 0.0 0.0 0.0 0.0 {voxel} 0.0 0.0 0.0 0.0 1.0 0.0"
    return f"""    <ViewRegistration timepoint="0" setup="{setup}">
      <ViewTransform type="affine">
        <affine>{matrix}</affine>
      </ViewTransform>
    </ViewRegistration>"""


def _attributes(name: str, rows: list[str]) -> str:
    """Write one attribute block of the view setups."""
    body = "\n".join(rows)
    return f'      <Attributes name="{name}">\n{body}\n      </Attributes>'


def _named(tag: str, index: int, name: str) -> str:
    """Write one entry of an attribute block that has a name."""
    return (
        f"        <{tag}>\n          <id>{index}</id>\n"
        f"          <name>{escape(name)}</name>\n        </{tag}>"
    )


def _display(setup: int, color: tuple[int, int, int]) -> str:
    """Write one channel's display settings."""
    red, green, blue = color
    return (
        f"        <Displaysettings>\n          <id>{setup}</id>\n"
        "          <isset>true</isset>\n"
        f"          <color>{red} {green} {blue} 255</color>\n"
        "          <min>0.0</min>\n          <max>255.0</max>\n"
        "          <Projection_Mode>Sum</Projection_Mode>\n"
        "          <islabelimage>false</islabelimage>\n"
        "          <lutname />\n        </Displaysettings>"
    )


def dataset_xml(slices: list[AbbaSlice]) -> str:
    """Write the BigDataViewer dataset that opens every section's channels."""
    openers = json.dumps([_opener(item) for item in slices], separators=(",", ":"))
    setups: list[str] = []
    registrations: list[str] = []
    display: list[str] = []
    tiles: list[str] = []
    for index, item in enumerate(slices):
        for channel in range(item.channels):
            setup = len(setups)
            setups.append(_setup(setup, index, item, channel))
            registrations.append(_registration(setup, item))
            display.append(_display(setup, _color(item, channel)))
            tiles.append(_named("Tile", setup, str(setup)))
    names = [item.path.name for item in slices]
    widest = max(item.channels for item in slices)
    blocks = [
        _attributes(
            "filename",
            [_named("filename", i, n) for i, n in enumerate(names)],
        ),
        _attributes(
            "seriesindex",
            ["        <seriesindex>\n          <id>0</id>\n        </seriesindex>"],
        ),
        _attributes("illumination", [_named("Illumination", 0, "0")]),
        _attributes(
            "imagename",
            [_named("imagename", i, n) for i, n in enumerate(names)],
        ),
        _attributes("channel", [_named("Channel", c, f"ch_{c}") for c in range(widest)]),
        _attributes("tile", tiles),
        _attributes("angle", [_named("Angle", 0, "0")]),
        _attributes("displaysettings", display),
    ]
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<SpimData version="0.2">\n'
        f'  <BasePath type="relative">{DATASET_FILE}</BasePath>\n'
        "  <SequenceDescription>\n"
        '    <ImageLoader format="spimreconstruction.openersimageloader">\n'
        "      <version>0.23.4</version>\n"
        f"      <openers>{escape(openers)}</openers>\n"
        "    </ImageLoader>\n    <ViewSetups>\n"
        + "\n".join(setups + blocks)
        + "\n    </ViewSetups>\n"
        '    <Timepoints type="range">\n      <first>0</first>\n'
        "      <last>0</last>\n    </Timepoints>\n    <MissingViews />\n"
        "  </SequenceDescription>\n  <ViewRegistrations>\n"
        + "\n".join(registrations)
        + "\n  </ViewRegistrations>\n</SpimData>\n"
    )


def _argb(color: tuple[int, int, int]) -> int:
    """Pack a colour as ABBA stores it: a signed 32-bit ARGB integer."""
    red, green, blue = color
    value = (255 << 24) | (red << 16) | (green << 8) | blue
    return value - (1 << 32)


def sources_json(slices: list[AbbaSlice]) -> list[JsonObject]:
    """List every channel source, as ABBA's ``sources.json``."""
    rows: list[JsonObject] = []
    for item in slices:
        for channel in range(item.channels):
            index = len(rows)
            source: JsonObject = {
                "source_name": f"{item.path.name}-ch_{channel}",
                "source_class": SOURCE_CLASS,
                "converter_class": CONVERTER,
                "source_id": index,
                "color": _argb(_color(item, channel)),
                "converter_setup_min": 0.0,
                "converter_setup_max": 255.0,
                "sac": {
                    "spimdata": {"datalocation": DATASET_FILE},
                    "viewsetup": index,
                },
                "string_metadata": {},
            }
            rows.append(source)
    return rows


def _register_action(registration: JsonObject) -> JsonObject:
    """Wrap a registration as ABBA's ``RegisterSliceAction``."""
    action: JsonObject = {
        "type": "RegisterSliceAction",
        "fixed_sources_preprocess": {"type": "SourcesIdentity"},
        "moving_sources_preprocess": {"type": "SourcesIdentity"},
        "registration": registration,
    }
    return action


def _affine_action(affine_mm: np.ndarray, name: str) -> JsonObject:
    """Write the affine step as ABBA's ``AffineRegistration``."""
    rows = cast("list[list[float]]", np.asarray(affine_mm).tolist())
    (a, b, x), (c, d, y) = rows[0], rows[1]
    numbers = [a, b, 0.0, x, c, d, 0.0, y, 0.0, 0.0, 1.0, 0.0]
    transform = json.dumps({"affinetransform3d": numbers}, indent=2)
    compact = json.dumps(numbers, separators=(",", ":"))
    registration: JsonObject = {
        "type": "AffineRegistration",
        "transform": transform,
        "parameters": {"transform": compact, "pz": "0"},
        "name": name,
    }
    return _register_action(registration)


def _warp_action(warp: AbbaWarp, location_mm: float, name: str) -> JsonObject:
    """Write the warp step as ABBA's ``BigWarpSource2DRegistration``."""
    atlas_side = cast("Json", np.asarray(warp.target_mm).T.tolist())
    section_side = cast("Json", np.asarray(warp.source_mm).T.tolist())
    spline: JsonObject = {
        "type": "ThinplateSplineTransform",
        "srcPts": atlas_side,
        "tgtPts": section_side,
    }
    reach = WARP_REACH_MM
    transform: JsonObject = {
        "type": "BoundedRealTransform",
        "realTransform": {
            "type": "InvertibleWrapped2DTransformAs3D",
            "wrappedTransform": {
                "type": "WrappedIterativeInvertibleRealTransform",
                "wrappedTransform": spline,
            },
        },
        "interval_min": [-reach, -reach, location_mm - WARP_HALF_DEPTH_MM],
        "interval_max": [reach, reach, location_mm + WARP_HALF_DEPTH_MM],
    }
    registration: JsonObject = {
        "type": "BigWarpSource2DRegistration",
        "transform": json.dumps(transform, indent=2),
        "parameters": dict(warp.parameters),
        "name": name,
    }
    return _register_action(registration)


def _slice_entry(item: AbbaSlice, first: int) -> JsonObject:
    """Write one slice's actions; its sources are numbered from *first*."""
    indexes: Json = list(range(first, first + item.channels))
    create: JsonObject = {
        "type": "CreateSliceAction",
        "original_sources": {"source_indexes": indexes},
        "original_location": item.location_mm,
        "final_thicknessCorrection": 1.0,
        "final_zShiftCorrection": 0.0,
    }
    move: JsonObject = {
        "type": "MoveSliceAction",
        "z_mm": item.atlas_z_mm,
        "location": item.location_mm,
    }
    actions: list[Json] = [
        create,
        move,
        _affine_action(item.affine_mm, f"LangSlice affine [{item.path.name}]"),
    ]
    if item.warp is not None:
        name = f"LangSlice warp [{item.path.name}]"
        actions.append(_warp_action(item.warp, item.location_mm, name))
    entry: JsonObject = {
        "actions": actions,
        "preTransform": {"affinetransform3d": list(IDENTITY_3D)},
    }
    return entry


def state_json(slices: list[AbbaSlice], rotation_x: float, rotation_y: float) -> JsonObject:
    """Write ABBA's ``state.json`` for the slices at these rotations."""
    entries: list[Json] = []
    first = 0
    for item in slices:
        entries.append(_slice_entry(item, first))
        first += item.channels
    state: JsonObject = {
        "version": ABBA_VERSION,
        "rotationX": float(rotation_x),
        "rotationY": float(rotation_y),
        "slices_state_list": entries,
    }
    return state


def project_bytes(slices: list[AbbaSlice], rotation_x: float, rotation_y: float) -> bytes:
    """Write the whole ``.abba`` file."""
    if not slices:
        raise ValueError("no placed section to write")
    state = state_json(slices, rotation_x, rotation_y)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sources.json", json.dumps(sources_json(slices), indent=2))
        archive.writestr("state.json", json.dumps(state, indent=2))
        archive.writestr(DATASET_FILE, dataset_xml(slices))
    return buffer.getvalue()


def _tiff_channels(path: Path) -> tuple[int, bool]:
    """Count the channels Bio-Formats opens a TIFF as."""
    with tifffile.TiffFile(path) as tiff:
        series = tiff.series[0]
        shape = dict(zip(series.axes, series.shape, strict=True))
    if "S" in shape:
        return int(shape["S"]) * int(shape.get("C", 1)), True
    if "C" in shape:
        return int(shape["C"]), False
    return int(shape.get("I", 1)), False


def image_channels(path: Path) -> tuple[int, bool]:
    """Count the channel sources Bio-Formats opens a file as, and whether it is RGB."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        return _tiff_channels(path)
    try:
        with Image.open(path) as image:
            mode = image.mode
    except OSError as exc:
        message = f"{path.name}: not an image file ABBA can open ({exc})"
        raise ValueError(message) from exc
    if mode in RGB_MODES:
        return RGB_MODES[mode], True
    return 1, False


EXPORT_RECORD = "abba_export.json"
UM_PER_MM = 1000.0
OPENING_NOTE = (
    "Open in ABBA 0.25 with File > Load State on the Allen Brain Adult Mouse "
    "Brain CCF 2017 (v3p1) atlas, started coronal. Each section opens from "
    "its own image file; a warp is a BigWarp registration, editable with "
    "Edit last registration."
)


@dataclass(frozen=True)
class _Section:
    """One section on its way into the file."""

    section: SectionRecord
    frame: SectionFrame
    placement: AbbaPlacement
    item: AbbaSlice
    record: DeformableRecord | None


def project_name(state: Stack) -> str:
    """Name the project file after the image folder."""
    stem = Path(str(state.image_folder or "")).name or "langslice"
    return f"{stem}.abba"


def warp_pairs(
    frame: SectionFrame,
    record: DeformableRecord,
    placement: AbbaPlacement,
    landmarks: int,
) -> WarpLandmarks:
    """Place one section's warp landmarks (run in a worker process)."""
    return world_landmarks(
        frame,
        record,
        placement.file_to_world,
        placement.native_to_world,
        max_points=landmarks,
    )


def _warp_step(
    section: SectionRecord, landmarks: WarpLandmarks
) -> tuple[AbbaWarp, dict[str, float]]:
    """Make the landmarks a warp step, with its error in micrometres."""
    atlas = landmarks.accuracy.atlas
    error = {
        "median": round(atlas.median_mm * UM_PER_MM, 2),
        "p99": round(atlas.p99_mm * UM_PER_MM, 2),
        "max": round(atlas.max_mm * UM_PER_MM, 2),
    }
    reference = section.deformation
    record_path = "" if reference is None else str(reference.record)
    parameters = {
        "langslice_record": record_path,
        "langslice_points": str(len(landmarks.source_mm)),
        "langslice_p99_error_mm": f"{atlas.p99_mm:.6f}",
        "langslice_max_error_mm": f"{atlas.max_mm:.6f}",
    }
    step = AbbaWarp(landmarks.source_mm, landmarks.target_mm, parameters)
    return step, error


def _check_stack(workspace: Workspace, state: Stack) -> None:
    """Refuse a stack ABBA cannot open as one project."""
    try:
        check_atlas(workspace.settings.atlas, "asr", state.plane)
    except ValueError as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
    if state.mixed_angles:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "ABBA slices a stack at one pair of cutting angles; set every "
            "section to the same angles first",
        )


def _frames(
    workspace: Workspace, state: Stack
) -> tuple[list[tuple[SectionRecord, SectionFrame]], list[dict[str, str]]]:
    """Return each section with a placement and its frame, and the rest."""
    skipped: list[dict[str, str]] = []
    framed: list[tuple[SectionRecord, SectionFrame]] = []
    for section in state.in_order():
        problem = placement_problem(state, section)
        if problem is not None:
            skipped.append({"id": section.id, "reason": problem})
            continue
        try:
            framed.append((section, section_frame(state, workspace, section)))
        except (OSError, ValueError) as exc:
            skipped.append({"id": section.id, "reason": str(exc)})
    return framed, skipped


def _prepare(
    placed: Placed,
    angles: tuple[float, float],
    warps: bool,
    framed: tuple[SectionRecord, SectionFrame],
) -> _Section | OSError | ValueError:
    """Carry one section's placement and file into ABBA's terms, or give its error."""
    section, frame = framed
    try:
        placement = abba_placement(frame, *angles)
        path = Path(placed.workspace.image_path(section.id))
        channels, rgb = image_channels(path)
        record = placed.warp(section)[0] if warps else None
    except (OSError, ValueError) as exc:
        logger.warning("Not exported to ABBA: %s", section.id, exc_info=True)
        return exc
    size = (int(frame.file_size[0]), int(frame.file_size[1]))
    item = AbbaSlice(
        path=path.resolve(),
        size=size,
        channels=channels,
        rgb=rgb,
        voxel_mm=placement.voxel_mm,
        location_mm=placement.location_mm,
        atlas_z_mm=placement.location_mm - LOCATION_TO_ATLAS_Z_MM,
        affine_mm=placement.affine_mm,
    )
    return _Section(section, frame, placement, item, record)


@dataclass(frozen=True)
class _Warped:
    """The slices with their warp steps, those left out, and the errors."""

    slices: list[AbbaSlice]
    skipped: list[dict[str, str]]
    errors: dict[str, dict[str, float]]


def _lean(record: DeformableRecord) -> DeformableRecord:
    """The part of a record a fit reads, which is what travels to a worker process: its forward
    field, footprint and placement, without the inverse field, the labels or the parent record,
    more than half of what the record holds."""
    return replace(
        record,
        inverse_field_mm=None,
        labels=record.labels[:0],
        parent=None,
        left_out=None,
        weights=None,
    )


def _with_warps(prepared: list[_Section], landmarks: int, workers: _FitWorkers) -> _Warped:
    """Add each deformation's warp step, placed by *workers*."""
    skipped: list[dict[str, str]] = []
    errors: dict[str, dict[str, float]] = {}
    warped = [(entry, entry.record) for entry in prepared if entry.record is not None]
    fits = [
        _Fit(entry.frame, _lean(record), entry.placement, landmarks) for entry, record in warped
    ]
    placed = dict(zip([entry.section.id for entry, _ in warped], workers.fit(fits), strict=True))
    slices: list[AbbaSlice] = []
    for entry in prepared:
        pairs = placed.get(entry.section.id)
        if pairs is None:
            slices.append(entry.item)
            continue
        try:
            if isinstance(pairs, Exception):
                raise pairs
            step, error = _warp_step(entry.section, pairs)
        except (OSError, ValueError) as exc:
            logger.warning("No warp for ABBA: %s", entry.section.id, exc_info=True)
            skipped.append({"id": entry.section.id, "reason": str(exc)})
            continue
        errors[entry.section.id] = error
        slices.append(replace(entry.item, warp=step))
    return _Warped(slices, skipped, errors)


@dataclass(frozen=True)
class _Fit:
    """One section's landmark fit, as it is sent to a worker process."""

    frame: SectionFrame
    record: DeformableRecord
    placement: AbbaPlacement
    landmarks: int


_Fitted = WarpLandmarks | OSError | ValueError


def _placed_pairs(fit: _Fit) -> _Fitted:
    """:func:`warp_pairs` of one section in a worker process, or its error."""
    try:
        return warp_pairs(fit.frame, fit.record, fit.placement, fit.landmarks)
    except (OSError, ValueError) as exc:
        return exc


def _import_here() -> None:
    """Do nothing: a worker sent this has imported this module to find it."""


def _start_workers(count: int) -> executor.WorkerPool | None:
    """Start *count* worker processes and have each import this module; None if none start."""
    try:
        pool = executor.WorkerPool(count, FIT_COST)
    except OSError as exc:
        logger.warning("no worker processes (%s): working here", exc)
        return None
    for _ in range(count):
        pool.submit(_import_here)
    return pool


class _FitWorkers:
    """The worker processes of the landmark fits, started when the export begins.

    Starting them and having each import this module takes as long as reading the sections, so they
    start in the background and the first fit is sent once both are done. The workers' cores are
    taken once, whole, for as long as they run: a turn each, taken as every fit is sent, waits its
    turn at the machine's slots one after another. A single fit, or workers that do not start,
    fit in this process."""

    def __init__(self, fits: int) -> None:
        count = executor.workers_for(fits, FIT_COST)
        self._started: Future[executor.WorkerPool | None] | None = None
        with contextlib.ExitStack() as stack:
            if count > 1:
                stack.enter_context(executor.turns(executor.Cost(cpu=count)))
                starter = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="abba"))
                self._started = starter.submit(
                    contextvars.copy_context().run, _start_workers, count
                )
                stack.callback(self._stop)
            self._exit = stack.pop_all()

    def __enter__(self) -> _FitWorkers:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._exit.close()

    def _stop(self) -> None:
        pool = None if self._started is None else self._started.result()
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    def fit(self, fits: Sequence[_Fit]) -> list[_Fitted]:
        """Place each section's landmarks, in order; the first error a fit raises is raised."""
        pool = None if self._started is None else self._started.result()
        if pool is None:
            return [self._fit_here(fit) for fit in fits]
        futures = [pool.submit(_placed_pairs, fit) for fit in fits]
        return [future.result() for future in futures]

    @staticmethod
    def _fit_here(fit: _Fit) -> _Fitted:
        with executor.turns(FIT_COST):
            return _placed_pairs(fit)


@dataclass(frozen=True)
class Abba:
    """The ABBA project file.

    Attributes
    ----------
    warps
        Whether applied deformations are written as warp steps (False: the
        linear placements only).
    landmarks
        The most landmark pairs per warp, 16 to :data:`MAX_POINTS` (1089,
        the default: about 2.5 um from the deformation at the median);
        fewer follow it less closely (331CTX: 100 about 45 um, 16 about
        140 um, more than its warps move the tissue).
    """

    name: str
    label: str
    about: str
    group: ExportGroup | None = ExportGroup.ADJUST
    slow: str = ""
    warps: bool = True
    landmarks: int = MAX_POINTS

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the project file in *out* and its record beside it.
        ``BAD_ARGUMENT`` when the sections' cutting angles differ, for an atlas
        or plane ABBA cannot open, or a landmark count out of range;
        ``PRECONDITION`` when no section could be written."""
        try:
            budget(max_points=self.landmarks)
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        started = time.perf_counter()
        state = placed.state
        _check_stack(placed.workspace, state)
        fits = sum(applied(state, section) is not None for section in state.in_order())
        with _FitWorkers(fits if self.warps else 0) as workers:
            framed, skipped = _frames(placed.workspace, state)
            if not framed:
                raise nothing_placed(skipped)
            first = framed[0][1]
            angles = rotations(first.placement.plane.pitch_deg, first.placement.plane.yaw_deg)
            read = executor.map(
                partial(_prepare, placed, angles, self.warps), framed, cost=READ_COST
            )
            prepared: list[_Section] = []
            for entry, section in zip(framed, read, strict=True):
                if isinstance(section, Exception):
                    skipped.append({"id": entry[0].id, "reason": str(section)})
                else:
                    prepared.append(section)
            warped = _with_warps(prepared, self.landmarks, workers)
        skipped += warped.skipped
        errors, slices = warped.errors, warped.slices
        if not slices:
            raise RefusedError(
                RefusalCode.PRECONDITION,
                "no section could be written for ABBA; each skipped section's reason is under "
                "skipped: place the section first",
                skipped=skipped,
            )
        target = out / project_name(state)
        names = {item.path.name for item in slices}
        written = [e.section.id for e in prepared if e.item.path.name in names]
        facts = {"warped": sorted(errors), "landmarks": self.landmarks, "warp_error_um": errors}
        message = f"{len(written)} sections"
        if errors:
            typical = statistics.median(row["median"] for row in errors.values())
            message += (
                f", {len(errors)} with their warp (at most {self.landmarks}"
                f" landmarks, {typical:.0f} µm from LangSlice's at the median)"
            )
        if placed.persist:
            with atomic_file(target) as handle:
                handle.write(project_bytes(slices, *angles))
            write_json_atomic(
                str(target.parent / EXPORT_RECORD),
                {
                    "project": target.name,
                    "rotation_x_rad": angles[0],
                    "rotation_y_rad": angles[1],
                    "sections": written,
                    "warped": facts["warped"],
                    "landmarks": self.landmarks,
                    "skipped": skipped,
                    "warp_error_um": errors,
                    "note": OPENING_NOTE,
                },
            )
        return Written(
            path=str(target),
            message=message,
            files=[(str(target), "abba"), (str(target.parent / EXPORT_RECORD), "abba_record")],
            sections=written,
            skipped=skipped,
            written=placed.persist,
            seconds=time.perf_counter() - started,
            facts=facts,
        )
