"""A job as one ZIP the run viewer page opens, ``exports/viewer/<job name>.zip``, with the page
beside it (``docs/reference/file_formats.md``): per section its image as deep-zoom JPEG tiles
in display pixels (the file turned and flipped as LangSlice shows it, each level half the one
below) and its atlas borders as rings in those pixels, for each layer (the registration, the
same before its warp, and each job in ``compare``)."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from langslice import __version__
from langslice.core.atlas.ontology import (
    RING_UNIT_PX,
    DetailLevel,
    Ontology,
    detail_levels,
    region_table,
)
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import turned
from langslice.core.maps.section_maps import placement_problem, section_frame, section_grid
from langslice.core.refusal import RefusedError
from langslice.core.sections.images import auto_limits, channel_colors
from langslice.core.sections.native import MAX_READ_PIXELS, section_region, window_planes, windowed
from langslice.core.sections.reading import (
    RGB_CHANNEL_NAMES,
    IntensityRange,
    read_pages,
    section_file,
)
from langslice.core.space import atlas_facts
from langslice.core.stack.section import SectionRecord
from langslice.job.exports.outlines import label_grid, trace
from langslice.job.exports.placed import Placed, Skipped, ViewerFacts, Written, sections_cost
from langslice.job.folder.layout import JOB_DIRNAME
from langslice.job.folder.opening import NoJobError, context, find, read_spec
from langslice.job.project import safe_name
from langslice.runtime import executor
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.workspace import Workspace

Stage = Literal["warped", "linear", "positioned", "unplaced"]
ImageMode = Literal["rgb", "channels"]
Box = tuple[int, int, int, int]
Tile = tuple[int, int, np.ndarray]
Entries = list[tuple[str, bytes]]


@dataclass(frozen=True)
class ViewerZip:
    """The zip's fixed facts: ``run.json``'s format and version, the page (in the package and
    beside the zip), the thumbnail's long edge, the JPEG qualities, the threads at most, a
    section's memory in flight, and the tiles: ``tile_px`` a side plus ``overlap_px`` on every
    side but the image's edge (Deep Zoom's), blocks of ``2 ** block_levels`` tiles a side,
    reads of at most ``chunk_max_px`` a side."""

    format_name: str = "langslice-viewer"
    version: int = 2
    page_source: str = "viewer.html"
    page_file: str = "index.html"
    thumb_long_edge_px: int = 384
    tile_quality: int = 88
    thumb_quality: int = 92
    max_workers: int = 4
    bytes_per_file_px: int = 24
    min_section_bytes: int = 64 * 1024 * 1024
    windowed_section_bytes: int = 256 * 1024 * 1024
    tile_px: int = 512
    overlap_px: int = 1
    block_levels: int = 2
    chunk_max_px: int = 4096


VIEWER_ZIP = ViewerZip()


def job_name(folder: Path) -> str:
    """A job's name: its image folder's for a job beside its images, else its own folder's."""
    return (folder.parent if folder.name == JOB_DIRNAME else folder).name or "langslice"


def _shift(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def _ceil(value: int, unit: int) -> int:
    return -(-value // unit)


@dataclass(frozen=True)
class Orientation:
    """How a section's file lies on its display, turned then flipped: ``to_display`` 3x3 on
    continuous ``[x, y, 1]``, from LangSlice's own grids of the section, and the display's
    ``size``."""

    file_size: tuple[int, int]
    size: tuple[int, int]
    to_display: np.ndarray

    @classmethod
    def of(cls, file_size: tuple[int, int], rotation_deg: int, *, flip: bool) -> Orientation:
        """The orientation of a file of *file_size* shown turned by *rotation_deg*, *flip*."""
        size = turned(file_size, rotation_deg)
        stored = section_grid(
            file_size, size, rotation_deg, flip=flip, space="stored", spacing_mm=1.0
        )
        shown = section_grid(size, size, rotation_deg, flip=flip, space="oriented", spacing_mm=1.0)
        centres = np.linalg.inv(shown.affine) @ stored.affine
        exact = np.rint(_shift(0.5, 0.5) @ centres @ _shift(-0.5, -0.5))
        return cls((int(file_size[0]), int(file_size[1])), size, exact)

    def file_box(self, box: Box) -> Box:
        """The file pixels ``(x0, y0, x1, y1)`` under the display box *box*."""
        x0, y0, x1, y1 = box
        back = np.linalg.inv(self.to_display) @ np.array([[x0, y0, 1.0], [x1, y1, 1.0]]).T
        low, high = np.rint(back.min(axis=1)).astype(int), np.rint(back.max(axis=1)).astype(int)
        return int(low[0]), int(low[1]), int(high[0]), int(high[1])

    def orient(self, planes: np.ndarray) -> np.ndarray:
        """File-oriented planes ``(channels, rows, cols)`` as the display shows them."""
        linear = self.to_display[:2, :2]
        swapped = abs(linear[0, 0]) < 0.5
        held = planes.transpose(0, 2, 1) if swapped else planes
        if (linear[0, 1] if swapped else linear[0, 0]) < 0:
            held = held[:, :, ::-1]
        if (linear[1, 0] if swapped else linear[1, 1]) < 0:
            held = held[:, ::-1, :]
        return np.ascontiguousarray(held)


def halve(planes: np.ndarray) -> np.ndarray:
    """*planes* ``(channels, rows, cols)`` at half size by area averaging; an odd last row or
    column is averaged on its own."""
    rows, cols = planes.shape[1:]
    if rows % 2:
        planes = np.concatenate([planes, planes[:, -1:, :]], axis=1)
    if cols % 2:
        planes = np.concatenate([planes, planes[:, :, -1:]], axis=2)
    size = (planes.shape[2] // 2, planes.shape[1] // 2)
    return np.stack(
        [cv2.resize(np.ascontiguousarray(p), size, interpolation=cv2.INTER_AREA) for p in planes]
    )


def _resized(plane: np.ndarray, size: tuple[int, int], method: int) -> np.ndarray:
    return np.asarray(cv2.resize(plane.astype(np.float32), size, interpolation=method))


def as_bytes(planes: np.ndarray) -> np.ndarray:
    """Planes rounded to 8 bits."""
    return np.clip(np.rint(planes), 0, 255).astype(np.uint8)


@dataclass
class Shown:
    """One section as the zip shows it: its file's pixels as working-plane values (float32,
    0 to 255, a plane per channel; a windowable file read window by window, any other decoded
    once until :meth:`release`), on the display of ``orientation`` in ``levels`` levels (the
    last one tile), and its channels' default ``limits``."""

    workspace: Workspace
    record: SectionRecord
    path: str
    names: tuple[str, ...]
    ranges: dict[str, IntensityRange]
    pages: int
    is_windowed: bool
    orientation: Orientation
    levels: int
    limits: list[tuple[float, float]] = field(default_factory=list[tuple[float, float]])
    decoded: list[np.ndarray] | None = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def open(cls, workspace: Workspace, record: SectionRecord) -> Shown | Skipped:
        """The file of *record* with its channels as the workspace reads them, or skipped."""
        try:
            path = workspace.image_path(record.id)
            windows = record.id in workspace.originals or windowed(path)
            names, ranges = (
                tuple(workspace.channel_names(record.id)),
                workspace.intensity_ranges(record.id),
            )
            size, pages = workspace.file_size(record.id), section_file(path).pages
        except IMAGE_FAILURES as exc:
            return Skipped(record.id, f"the image cannot be read: {exc}")
        orientation = Orientation.of(size, int(record.rotation_deg), flip=bool(record.flip))
        levels = 1
        while max(_ceil(edge, 1 << (levels - 1)) for edge in orientation.size) > (
            VIEWER_ZIP.tile_px
        ):
            levels += 1
        return cls(workspace, record, path, names, ranges, pages, windows, orientation, levels)

    @property
    def size(self) -> tuple[int, int]:
        """Level 0's ``(width, height)``."""
        return self.orientation.size

    @property
    def memory_bytes(self) -> int:
        """The section's memory in flight."""
        if self.is_windowed:
            return VIEWER_ZIP.windowed_section_bytes
        width, height = self.orientation.file_size
        return max(VIEWER_ZIP.min_section_bytes, width * height * VIEWER_ZIP.bytes_per_file_px)

    @property
    def block_levels(self) -> int:
        """The levels one block makes (0 to this)."""
        return min(VIEWER_ZIP.block_levels, self.levels - 1)

    def level_size(self, level: int) -> tuple[int, int]:
        """Level *level*'s ``(width, height)``."""
        return _ceil(self.size[0], 1 << level), _ceil(self.size[1], 1 << level)

    def tiles(self, level: int) -> tuple[int, int]:
        """Level *level*'s ``(columns, rows)`` of tiles."""
        width, height = self.level_size(level)
        return _ceil(width, VIEWER_ZIP.tile_px), _ceil(height, VIEWER_ZIP.tile_px)

    def thumb_level(self) -> int:
        """The coarsest level whose long edge is still the thumbnail's or more (0 when none)."""
        level = 0
        while level + 1 < self.levels and max(self.level_size(level + 1)) >= (
            VIEWER_ZIP.thumb_long_edge_px
        ):
            level += 1
        return level

    def release(self) -> None:
        """Let a decoded file go."""
        with self.lock:
            self.decoded = None

    def planes(self, box: Box) -> np.ndarray:
        """The file pixels in *box* ``(x0, y0, x1, y1)``, ``(channels, rows, cols)``."""
        x0, y0, x1, y1 = box
        if self.is_windowed:
            region = section_region(self.workspace, self.record.id, box, 1)
            if region.stride != 1 or not math.isclose(region.downsample, 1.0):
                raise ValueError(f"{self.path}: a window of {box} was not read at full resolution")
            pages = region.pages
        else:
            with self.lock:
                if self.decoded is None:
                    self.decoded = read_pages(self.path)
                pages = [page[y0:y1, x0:x1] for page in self.decoded]
        if len(pages) == 1 and pages[0].dtype == np.uint8:
            page = pages[0]
            if page.ndim == 2:
                return np.ascontiguousarray(page[None], dtype=np.float32)
            if self.names == ("gray",):
                return np.ascontiguousarray(page[None, ..., 0], dtype=np.float32)
            return np.ascontiguousarray(page[..., :3].transpose(2, 0, 1), dtype=np.float32)
        planes = window_planes(pages, self.names, self.ranges)
        stacked = np.stack(planes).astype(np.float32, copy=False)
        stacked *= np.float32(255.0)
        return stacked

    def display(self, box: Box) -> np.ndarray:
        """Level-0 display pixels *box* ``(x0, y0, x1, y1)``, ``(channels, rows, cols)``
        float32, read in chunks of at most ``chunk_max_px`` a side."""
        x0, y0, x1, y1 = box
        most = int(math.sqrt(MAX_READ_PIXELS / max(1, self.pages)))
        step = max(1, min(VIEWER_ZIP.chunk_max_px, most))
        out = np.empty((0, 0, 0), dtype=np.float32)
        for cy in range(y0, y1, step):
            for cx in range(x0, x1, step):
                cx1, cy1 = min(cx + step, x1), min(cy + step, y1)
                shown = self.orientation.orient(
                    self.planes(self.orientation.file_box((cx, cy, cx1, cy1)))
                )
                if shown.shape[1:] != (cy1 - cy, cx1 - cx):
                    raise ValueError(
                        f"{self.path}: read {shown.shape[1:]} for {cy1 - cy, cx1 - cx}"
                    )
                if (cx, cy) == (x0, y0):
                    if (cx1, cy1) == (x1, y1):
                        return shown
                    out = np.empty((shown.shape[0], y1 - y0, x1 - x0), dtype=np.float32)
                out[:, cy - y0 : cy1 - y0, cx - x0 : cx1 - x0] = shown
        return out

    def cut(
        self, level: int, planes: np.ndarray, origin: tuple[int, int], cols: range, rows: range
    ) -> list[Tile]:
        """The tiles *cols* x *rows* of *level*, overlap included, cut from *planes* (level
        pixels from *origin*)."""
        width, height = self.level_size(level)
        size, overlap = VIEWER_ZIP.tile_px, VIEWER_ZIP.overlap_px
        found: list[Tile] = []
        for row in rows:
            for col in cols:
                x0 = col * size - (overlap if col > 0 else 0) - origin[0]
                y0 = row * size - (overlap if row > 0 else 0) - origin[1]
                x1 = min((col + 1) * size + overlap, width) - origin[0]
                y1 = min((row + 1) * size + overlap, height) - origin[1]
                tile = planes[:, y0:y1, x0:x1]
                if tile.shape[1:] != (y1 - y0, x1 - x0):
                    raise ValueError(f"tile {level}/{col}_{row} is {tile.shape[1:]}")
                found.append((col, row, tile))
        return found

    def box(self, at: tuple[int, int], level: int, margin: int = 0) -> Box:
        """The pixels ``(x0, y0, x1, y1)`` of level *level* the block *at* covers, *margin*
        level-0 pixels wider on every side but the image's edge."""
        span = VIEWER_ZIP.tile_px << self.block_levels
        width, height = self.level_size(level)
        x0, y0 = (max(0, (edge * span - margin) >> level) for edge in at)
        x1 = min(width, ((at[0] + 1) * span + margin) >> level)
        y1 = min(height, ((at[1] + 1) * span + margin) >> level)
        return x0, y0, x1, y1

    def block(
        self, at: tuple[int, int], keep: int, encode: Callable[[int, list[Tile]], Entries]
    ) -> tuple[Entries, int, int, np.ndarray]:
        """The block *at* ``(bx, by)``: its tiles of levels 0 to ``block_levels`` as *encode*
        makes them, and its part of level *keep* in 8 bits with that part's origin."""
        top = self.block_levels
        read = self.box(at, 0, 1 << top)
        planes = self.display(read)
        entries: Entries = []
        kept_at, kept = (0, 0), np.zeros((0, 0, 0), dtype=np.uint8)
        for level in range(top + 1):
            if level:
                planes = halve(planes)
            origin = (read[0] >> level, read[1] >> level)
            per = 1 << (top - level)
            cols, rows = self.tiles(level)
            within = (
                range(at[0] * per, min((at[0] + 1) * per, cols)),
                range(at[1] * per, min((at[1] + 1) * per, rows)),
            )
            entries += encode(level, self.cut(level, planes, origin, *within))
            if level == keep:
                x0, y0, x1, y1 = self.box(at, level)
                part = planes[:, y0 - origin[1] : y1 - origin[1], x0 - origin[0] : x1 - origin[0]]
                kept_at, kept = (x0, y0), as_bytes(part)
        return entries, *kept_at, kept


@dataclass(frozen=True)
class Layer:
    """A layer of borders: its key, its label, the stack it is traced from and, for another
    job's, its sections by image file name."""

    key: str
    label: str
    placed: Placed
    by_file: dict[str, SectionRecord] = field(default_factory=dict[str, SectionRecord])


def compared(placed: Placed, folder: str, number: int) -> Layer:
    """The job in *folder* as layer ``j<number>``; refused for a folder without a job, or a job
    on another atlas or plane."""
    from langslice.job.job import Job

    try:
        found = find(folder)
        spec = read_spec(found)
    except NoJobError as exc:
        raise RefusedError(f"compare: {exc}") from exc
    held = placed.workspace

    def load(name: str) -> BrainAtlas:
        return held.atlas if name == held.settings.atlas else held.atlas_loader(name)

    workspace = context(spec, found, atlas_loader=load)
    job = Job.load(spec, workspace, folder=found, persist=False)
    with job.reading():
        state = copy.deepcopy(job.state)
    if state.atlas != placed.state.atlas or state.plane != placed.state.plane:
        raise RefusedError(
            f"compare: the job in {found} is on {state.atlas} {state.plane}, this one on "
            f"{placed.state.atlas} {placed.state.plane}; compare jobs on the same atlas",
        )
    by_file = {Path(workspace.image_path(item.id)).name: item for item in state.in_order()}
    return Layer(f"j{number}", job_name(found), Placed(job, workspace, state), by_file)


@dataclass(frozen=True)
class Borders:
    """One section's stage, the layers it has borders in, its ``borders.json`` (None when
    unplaced), the region ids drawn and why it is unplaced."""

    stage: Stage
    layers: list[str]
    data: bytes | None
    drawn: set[int]
    unplaced: str = ""


def _borders(
    section: Shown, layers: list[Layer], ontology: Ontology, levels: list[DetailLevel]
) -> Borders:
    """Trace *section*'s borders in every layer it is placed in."""
    record, final = section.record, layers[0]
    problem = placement_problem(record)
    if problem is not None:
        return Borders("unplaced", [], None, set(), problem)
    try:
        frame = section_frame(final.placed.state, final.placed.workspace, record)
        warp = final.placed.warp(record)
    except (OSError, ValueError) as exc:
        return Borders("unplaced", [], None, set(), str(exc))
    stage: Stage = (
        "warped" if warp is not None else "linear" if record.transform is not None else "positioned"
    )
    jobs: list[tuple[str, Placed, SectionFrame, DeformableRecord | None]] = [
        ("final", final.placed, frame, warp)
    ]
    if warp is not None:
        jobs.append(("linear", final.placed, frame, None))
    for layer in layers[1:]:
        other = layer.by_file.get(Path(section.path).name)
        if other is None or placement_problem(other) is not None:
            continue
        try:
            other_frame = section_frame(layer.placed.state, layer.placed.workspace, other)
            jobs.append((layer.key, layer.placed, other_frame, layer.placed.warp(other)))
        except (OSError, ValueError):
            continue
    traced_levels: dict[str, object] = {}
    left: dict[str, object] = {}
    drawn: set[int] = set()
    width, height = section.orientation.file_size
    for key, placed, held_frame, held_warp in jobs:
        scale = np.diag([width / held_frame.file_size[0], height / held_frame.file_size[1], 1.0])
        grid = label_grid(placed.workspace.atlas, held_frame, held_warp)
        to_display = section.orientation.to_display @ scale @ grid.to_file(held_frame.file_size)
        traced = trace(ontology, grid, levels, to_display)
        traced_levels[key], left[key] = traced.levels, traced.left
        drawn |= traced.drawn
    data = {"unit": RING_UNIT_PX, "layers": traced_levels, "left": left}
    return Borders(stage, [job[0] for job in jobs], _compact(data), drawn)


def _compact(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("ascii")


def _jpeg(planes: np.ndarray, quality: int) -> bytes:
    shown = planes[0] if len(planes) == 1 else np.ascontiguousarray(planes[::-1].transpose(1, 2, 0))
    done, encoded = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not done:
        raise ValueError("a tile could not be encoded as JPEG")
    return encoded.tobytes()


@dataclass(frozen=True)
class Channel:
    """One channel's name, colour and default limits in mode ``channels``."""

    name: str
    color: tuple[int, int, int]
    limits: tuple[float, float]


@dataclass
class _Zip:
    """The zip being written: JPEG tiles stored, every other entry deflated, all stamped
    *stamp*; ``jpegs`` counts the JPEGs."""

    archive: zipfile.ZipFile
    stamp: tuple[int, int, int, int, int, int]
    jpegs: int = 0

    def put(self, name: str, data: bytes) -> None:
        """Add the entry *name* holding *data*."""
        info = zipfile.ZipInfo(name, date_time=self.stamp)
        jpeg = name.endswith(".jpg")
        info.compress_type = zipfile.ZIP_STORED if jpeg else zipfile.ZIP_DEFLATED
        self.archive.writestr(info, data)
        self.jpegs += int(jpeg)


def _opened(
    workspace: Workspace, records: list[SectionRecord]
) -> tuple[list[Shown], list[Skipped], ImageMode]:
    """The sections whose image can be read, the others, and the zip's image mode: RGB when
    every one is an 8-bit colour page, else each channel apart with its default limits;
    refused when none can be read."""
    opened = executor.parallel_map(
        lambda record: Shown.open(workspace, record), records, cost=executor.Cost(cpu=0)
    )
    skipped = [item for item in opened if isinstance(item, Skipped)]
    shown = [item for item in opened if isinstance(item, Shown)]
    if not shown:
        raise RefusedError(
            "no section's image could be read; each skipped section's reason is under skipped",
            skipped=[asdict(item) for item in skipped],
        )
    rgb = all(
        item.names == RGB_CHANNEL_NAMES
        and item.pages == 1
        and all(held == IntensityRange(0.0, 255.0) for held in item.ranges.values())
        for item in shown
    )
    if rgb:
        return shown, skipped, "rgb"

    def with_limits(item: Shown) -> Shown:
        planes = workspace.section_channels(item.record.id)[1]
        return replace(item, limits=auto_limits(list(planes)))

    return executor.parallel_map(with_limits, shown, cost=executor.Cost(cpu=0)), skipped, "channels"


def write_viewer(stack: Placed, sections: Sequence[str], compare: Sequence[str]) -> Written:
    """Write the zip of *sections* (every section when empty), with each job folder in
    *compare* as a layer, and the page beside it; refused when no section's image can be read."""
    title = job_name(Path(stack.job.layout.folder))
    layers = [Layer("final", title if compare else "Registration", stack)]
    layers += [compared(stack, item, number) for number, item in enumerate(compare, 1)]
    shown, skipped, mode = _opened(
        stack.workspace, [r for r in stack.state.in_order() if not sections or r.id in sections]
    )
    cost = sections_cost(max(item.memory_bytes for item in shown))
    ontology = stack.workspace.atlas.ontology
    levels = detail_levels(ontology)
    borders = executor.parallel_map(
        lambda item: _borders(item, layers, ontology, levels), shown, cost=cost
    )
    channels = _channels(shown, mode)
    final, *others = layers
    label = "Before warp" if not others else f"{final.label}, before warp"
    listed = [final, Layer("linear", label, final.placed), *others]
    if not any("linear" in traced.layers for traced in borders):
        listed.pop(1)
    facts = atlas_facts(stack.workspace.atlas)
    run = {
        "format": VIEWER_ZIP.format_name,
        "version": VIEWER_ZIP.version,
        "title": title,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "langslice": __version__,
        "atlas": {"name": facts.name, "resolution_um": list(facts.resolution_um)},
        "plane": str(stack.state.plane),
        "tile": {"size": VIEWER_ZIP.tile_px, "overlap": VIEWER_ZIP.overlap_px, "format": "jpg"},
        "image": {"mode": mode, "channels": [asdict(item) for item in channels]},
        "levels": [{"key": lv.key, "label": lv.label, "depth": lv.depth} for lv in levels],
        "layers": [{"key": layer.key, "label": layer.label} for layer in listed],
        "regions": region_table(ontology, {sid for item in borders for sid in item.drawn}),
        "sections": [
            _entry(item, f"{index:03d}", traced, mode)
            for index, (item, traced) in enumerate(zip(shown, borders, strict=True))
        ],
    }
    path = stack.out / "viewer" / f"{safe_name(title)}.zip"
    tiles = _write_zip(path, shown, borders, run, mode=mode, cost=cost, channels=channels)
    files = [path]
    page = Path(__file__).with_name(VIEWER_ZIP.page_source)
    if page.is_file():
        with atomic_file(path.parent / VIEWER_ZIP.page_file, "wb") as copied:
            copied.write(page.read_bytes())
        files.append(path.parent / VIEWER_ZIP.page_file)
    return Written(
        path=path,
        message=f"{len(shown)} sections, {tiles} tiles",
        files=files,
        sections=[section.record.id for section in shown],
        skipped=skipped,
        facts=ViewerFacts(
            tiles=tiles,
            layers=[layer.key for layer in listed],
            unplaced=[
                Skipped(item.record.id, traced.unplaced)
                for item, traced in zip(shown, borders, strict=True)
                if traced.unplaced
            ],
        ),
    )


def _write_zip(
    path: Path,
    shown: list[Shown],
    borders: list[Borders],
    run: Mapping[str, object],
    *,
    mode: ImageMode,
    cost: executor.Cost,
    channels: list[Channel],
) -> int:
    """Write the zip: each section's tiles, thumbnail and borders, then ``run.json``; the
    tiles written."""
    now = time.localtime()
    stamp = (now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        atomic_file(path, "wb") as handle,
        zipfile.ZipFile(handle, "w", allowZip64=True) as archive,
    ):
        written = _Zip(archive, stamp)
        for index, (section, traced) in enumerate(zip(shown, borders, strict=True)):
            key = f"{index:03d}"
            thumb = _tiles(written, section, key, mode, cost)
            look = _jpeg(_look(thumb, channels, mode), VIEWER_ZIP.thumb_quality)
            written.put(f"sections/{key}/thumb.jpg", look)
            if traced.data is not None:
                written.put(f"sections/{key}/borders.json", traced.data)
        written.put("run.json", _compact(run))
    return written.jpegs - len(shown)


def _tiles(
    written: _Zip, section: Shown, key: str, mode: ImageMode, cost: executor.Cost
) -> np.ndarray:
    """Write *section*'s tiles: its blocks a few at a time on the machine's cores, then the
    levels above from the whole image at the coarsest level a block makes; its image at the
    thumbnail's level."""
    thumb_level, top = section.thumb_level(), section.block_levels
    keep = min(top, thumb_level)
    quality = VIEWER_ZIP.tile_quality

    def encode(level: int, tiles: list[Tile]) -> Entries:
        found: Entries = []
        for col, row, planes in tiles:
            stem = f"sections/{key}/tiles/{level}/{col}_{row}"
            if mode == "rgb":
                found.append((f"{stem}.jpg", _jpeg(as_bytes(planes), quality)))
            else:
                found += [
                    (f"{stem}_{c}.jpg", _jpeg(as_bytes(planes[c : c + 1]), quality))
                    for c in range(len(planes))
                ]
        return found

    width, height = section.level_size(keep)
    whole = np.zeros((0, height, width), dtype=np.uint8)
    span = VIEWER_ZIP.tile_px << top
    columns, rows = _ceil(section.size[0], span), _ceil(section.size[1], span)
    blocks = [(bx, by) for by in range(rows) for bx in range(columns)]
    batch = min(VIEWER_ZIP.max_workers, executor.workers_for(len(blocks), cost))
    for start in range(0, len(blocks), batch):
        made = executor.parallel_map(
            lambda at: section.block(at, keep, encode), blocks[start : start + batch], cost=cost
        )
        for entries, x0, y0, part in made:
            for name, data in entries:
                written.put(name, data)
            if len(whole) == 0:
                whole = np.zeros((len(part), height, width), dtype=np.uint8)
            whole[:, y0 : y0 + part.shape[1], x0 : x0 + part.shape[2]] = part
    section.release()
    thumb = whole
    planes = whole.astype(np.float32)
    for level in range(keep + 1, section.levels):
        planes = halve(planes)
        if level > top:
            cols, rows = section.tiles(level)
            cut = section.cut(level, planes, (0, 0), range(cols), range(rows))
            for name, data in encode(level, cut):
                written.put(name, data)
        if level == thumb_level:
            thumb = as_bytes(planes)
    return thumb


def _entry(section: Shown, key: str, borders: Borders, mode: ImageMode) -> dict[str, object]:
    """The section's entry of ``run.json``."""
    record = section.record
    um, _given = section.workspace.calibration(record.id)
    position = float(record.position_mm)
    entry: dict[str, object] = {
        "key": key,
        "id": record.id,
        "file": Path(section.path).name,
        "size": list(section.size),
        "levels": section.levels,
        "um_per_px": None if um is None else float(um),
        "position_mm": position if math.isfinite(position) else None,
        "pitch_deg": float(record.pitch_deg),
        "yaw_deg": float(record.yaw_deg),
        "rotation_deg": int(record.rotation_deg),
        "flip": bool(record.flip),
        "stage": borders.stage,
        "layers": borders.layers,
        "damage": record.damage_note,
    }
    if mode == "channels":
        entry["channel_limits"] = [[round(lo, 2), round(hi, 2)] for lo, hi in section.limits]
    return entry


def _channels(shown: list[Shown], mode: ImageMode) -> list[Channel]:
    """Each channel's name, colour and limits (the sections' medians) in mode ``channels``."""
    if mode == "rgb":
        return []
    out: list[Channel] = []
    for index, (name, _word, colour) in enumerate(channel_colors(list(shown[0].names))):
        held = [item.limits[index] for item in shown if index < len(item.limits)]
        low = float(np.median([lo for lo, _hi in held])) if held else 0.0
        high = float(np.median([hi for _lo, hi in held])) if held else 255.0
        out.append(Channel(name, colour, (round(low, 2), round(high, 2))))
    return out


def _look(planes: np.ndarray, channels: list[Channel], mode: ImageMode) -> np.ndarray:
    """The thumbnail: *planes* at the thumbnail's long edge, in the default look."""
    _count, height, width = planes.shape
    scale = VIEWER_ZIP.thumb_long_edge_px / float(max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = np.stack([_resized(plane, size, method) for plane in planes])
    if mode == "rgb":
        return as_bytes(small)
    total = np.zeros((3, size[1], size[0]), dtype=np.float32)
    for plane, channel in zip(small, channels, strict=False):
        low, high = channel.limits
        stretched = np.clip((plane - low) / max(high - low, 1e-6), 0.0, 1.0)
        total += stretched[None] * np.asarray(channel.color, dtype=np.float32)[:, None, None]
    return as_bytes(total)
