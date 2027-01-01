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
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np

from langslice import __version__
from langslice.core.atlas.detail import RING_UNIT_PX, DetailLevel, detail_levels, region_table
from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import turned
from langslice.core.maps.section_maps import placement_problem, section_frame, section_grid
from langslice.core.refusal import RefusedError
from langslice.core.sections.channels import auto_limits, channel_colors
from langslice.core.sections.native import MAX_READ_PIXELS, section_region, window_planes, windowed
from langslice.core.sections.reading import (
    RGB_CHANNEL_NAMES,
    IntensityRange,
    page_count,
    read_pages,
)
from langslice.core.space import atlas_facts
from langslice.core.stack.section import SectionRecord
from langslice.job.exports.outlines import label_grid, trace
from langslice.job.exports.placed import Placed, Skipped, ViewerFacts, Written, sections_cost
from langslice.job.folder.layout import JOB_DIRNAME
from langslice.job.folder.opening import NoJob, context, find, read_spec
from langslice.job.project import safe_name
from langslice.runtime import executor
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace

Stage = Literal["warped", "linear", "positioned", "unplaced"]
ImageMode = Literal["rgb", "channels"]
Box = tuple[int, int, int, int]
Entries = list[tuple[str, bytes]]


@dataclass(frozen=True)
class ViewerZip:
    """The zip's fixed facts: ``run.json``'s format and version, the page's file (in the package
    and beside the zip), the thumbnail's long edge, the JPEG qualities, the threads at most, a
    section's memory in flight, and the tiles: ``tile_px`` a side and ``overlap_px`` more on
    every side but the image's edge (Deep Zoom's convention), blocks of ``2 ** block_levels``
    tiles a side, reads of the file at most ``chunk_max_px`` a side."""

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


@dataclass(frozen=True)
class Orientation:
    """How a section's file lies on its display, turned then flipped: ``to_display`` 3x3 on
    continuous ``[x, y, 1]``, from LangSlice's own grids of the section, and the display's
    ``size``."""

    file_size: tuple[int, int]
    size: tuple[int, int]
    to_display: np.ndarray

    @classmethod
    def of(cls, file_size: tuple[int, int], rotation_deg: int, flip: bool) -> Orientation:
        """The orientation of a file of *file_size* shown turned by *rotation_deg*, *flip*."""
        size = turned(file_size, rotation_deg)
        stored = section_grid(file_size, size, rotation_deg, flip, space="stored", spacing_mm=1.0)
        shown = section_grid(size, size, rotation_deg, flip, space="oriented", spacing_mm=1.0)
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
        swapped = linear[0, 0] == 0.0
        held = planes.transpose(0, 2, 1) if swapped else planes
        if (linear[0, 1] if swapped else linear[0, 0]) < 0:
            held = held[:, :, ::-1]
        if (linear[1, 0] if swapped else linear[1, 1]) < 0:
            held = held[:, ::-1, :]
        return np.ascontiguousarray(held)


@dataclass
class Source:
    """One section file's pixels as working-plane values (float32, 0 to 255, one plane per
    channel): a windowable file read window by window, any other decoded once until
    :meth:`release`."""

    workspace: Workspace
    section_id: str
    path: str
    names: tuple[str, ...]
    ranges: dict[str, IntensityRange]
    pages: int
    file_size: tuple[int, int]
    is_windowed: bool
    decoded: list[np.ndarray] | None = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def open(cls, workspace: Workspace, section_id: str) -> Source:
        """The file of *section_id*, with its channels as the workspace reads them."""
        path = workspace.image_path(section_id)
        windows = section_id in workspace.originals or windowed(path)
        names = tuple(workspace.channel_names(section_id))
        ranges = workspace.intensity_ranges(section_id)
        size = workspace.file_size(section_id)
        return cls(workspace, section_id, path, names, ranges, page_count(path), size, windows)

    def release(self) -> None:
        """Let a decoded file go."""
        with self.lock:
            self.decoded = None

    def planes(self, box: Box) -> np.ndarray:
        """The file pixels in *box* ``(x0, y0, x1, y1)``, ``(channels, rows, cols)``."""
        x0, y0, x1, y1 = box
        if self.is_windowed:
            region = section_region(self.workspace, self.section_id, box, 1)
            if region.stride != 1 or region.downsample != 1.0:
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


def as_bytes(planes: np.ndarray) -> np.ndarray:
    """Planes rounded to 8 bits."""
    return np.clip(np.rint(planes), 0, 255).astype(np.uint8)


def _ceil(value: int, unit: int) -> int:
    return -(-value // unit)


@dataclass(frozen=True)
class Pyramid:
    """One section's levels: level 0 of ``size`` display pixels, ``count`` levels, the last one
    fitting in one tile."""

    orientation: Orientation
    size: tuple[int, int]
    count: int

    @classmethod
    def of(cls, orientation: Orientation) -> Pyramid:
        """The pyramid of a section shown as *orientation*."""
        size, count = orientation.size, 1
        while max(_ceil(size[0], 1 << (count - 1)), _ceil(size[1], 1 << (count - 1))) > (
            VIEWER_ZIP.tile_px
        ):
            count += 1
        return cls(orientation, size, count)

    @property
    def block_levels(self) -> int:
        """The levels one block makes (0 to this)."""
        return min(VIEWER_ZIP.block_levels, self.count - 1)

    def level_size(self, level: int) -> tuple[int, int]:
        """Level *level*'s ``(width, height)``."""
        return _ceil(self.size[0], 1 << level), _ceil(self.size[1], 1 << level)

    def tiles(self, level: int) -> tuple[int, int]:
        """Level *level*'s ``(columns, rows)`` of tiles."""
        width, height = self.level_size(level)
        return _ceil(width, VIEWER_ZIP.tile_px), _ceil(height, VIEWER_ZIP.tile_px)

    def blocks(self) -> list[tuple[int, int]]:
        """Every block ``(bx, by)``, row by row."""
        span = VIEWER_ZIP.tile_px << self.block_levels
        cols, rows = _ceil(self.size[0], span), _ceil(self.size[1], span)
        return [(bx, by) for by in range(rows) for bx in range(cols)]

    def thumb_level(self) -> int:
        """The coarsest level whose long edge is still the thumbnail's or more (0 when none)."""
        level = 0
        while level + 1 < self.count and max(self.level_size(level + 1)) >= (
            VIEWER_ZIP.thumb_long_edge_px
        ):
            level += 1
        return level

    def cut(
        self, level: int, planes: np.ndarray, origin: tuple[int, int], cols: range, rows: range
    ) -> list[tuple[int, int, np.ndarray]]:
        """The tiles *cols* x *rows* of *level*, overlap included, cut from *planes* (level
        pixels from *origin*)."""
        width, height = self.level_size(level)
        size, overlap = VIEWER_ZIP.tile_px, VIEWER_ZIP.overlap_px
        found: list[tuple[int, int, np.ndarray]] = []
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


def read_display(source: Source, orientation: Orientation, box: Box) -> np.ndarray:
    """Level-0 display pixels *box* ``(x0, y0, x1, y1)``, ``(channels, rows, cols)`` float32,
    read in chunks of at most ``chunk_max_px`` a side."""
    x0, y0, x1, y1 = box
    step = max(
        1, min(VIEWER_ZIP.chunk_max_px, int(math.sqrt(MAX_READ_PIXELS / max(1, source.pages))))
    )
    out = np.empty((0, 0, 0), dtype=np.float32)
    for cy in range(y0, y1, step):
        for cx in range(x0, x1, step):
            cx1, cy1 = min(cx + step, x1), min(cy + step, y1)
            shown = orientation.orient(source.planes(orientation.file_box((cx, cy, cx1, cy1))))
            if shown.shape[1:] != (cy1 - cy, cx1 - cx):
                raise ValueError(f"{source.path}: read {shown.shape[1:]} for {cy1 - cy, cx1 - cx}")
            if (cx, cy) == (x0, y0):
                if (cx1, cy1) == (x1, y1):
                    return shown
                out = np.empty((shown.shape[0], y1 - y0, x1 - x0), dtype=np.float32)
            out[:, cy - y0 : cy1 - y0, cx - x0 : cx1 - x0] = shown
    return out


Encode = Callable[[int, list[tuple[int, int, np.ndarray]]], Entries]
"""``(level, [(col, row, tile planes), ...]) -> [(entry name, bytes), ...]``."""


def block(
    source: Source, pyramid: Pyramid, at: tuple[int, int], keep: int, encode: Encode
) -> tuple[Entries, int, int, np.ndarray]:
    """The block *at* ``(bx, by)``: its tiles of levels 0 to ``block_levels``, and its part of
    level *keep* in 8 bits with that part's origin."""
    top = pyramid.block_levels
    span, margin = VIEWER_ZIP.tile_px << top, 1 << top
    bx, by = at
    width, height = pyramid.size
    ax0, ay0 = max(0, bx * span - margin), max(0, by * span - margin)
    ax1, ay1 = min(width, (bx + 1) * span + margin), min(height, (by + 1) * span + margin)
    planes = read_display(source, pyramid.orientation, (ax0, ay0, ax1, ay1))
    entries: Entries = []
    kept_at, kept = (0, 0), np.zeros((0, 0, 0), dtype=np.uint8)
    for level in range(top + 1):
        if level:
            planes = halve(planes)
        origin = (ax0 >> level, ay0 >> level)
        per = 1 << (top - level)
        cols, rows = pyramid.tiles(level)
        within = (
            range(bx * per, min((bx + 1) * per, cols)),
            range(by * per, min((by + 1) * per, rows)),
        )
        entries += encode(level, pyramid.cut(level, planes, origin, *within))
        if level == keep:
            level_w, level_h = pyramid.level_size(level)
            kx0, ky0 = (bx * span) >> level, (by * span) >> level
            kx1 = min(((bx + 1) * span) >> level, level_w)
            ky1 = min(((by + 1) * span) >> level, level_h)
            part = planes[:, ky0 - origin[1] : ky1 - origin[1], kx0 - origin[0] : kx1 - origin[0]]
            kept_at, kept = (kx0, ky0), as_bytes(part)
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
    except NoJob as exc:
        raise RefusedError(f"compare: {exc}") from exc
    held = placed.workspace

    def load(name: str) -> Any:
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
class Plan:
    """One section as it goes into the zip, with its default channel limits."""

    key: str
    record: SectionRecord
    file: str
    um_per_px: float | None
    source: Source
    pyramid: Pyramid
    limits: list[tuple[float, float]]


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
    plan: Plan, layers: list[Layer], ontology: Ontology, levels: list[DetailLevel]
) -> Borders:
    """Trace *plan*'s borders in every layer it is placed in."""
    record, final = plan.record, layers[0]
    problem = placement_problem(final.placed.state, record)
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
    jobs = [("final", final.placed, frame, warp)]
    if warp is not None:
        jobs.append(("linear", final.placed, frame, None))
    for layer in layers[1:]:
        other = layer.by_file.get(plan.file)
        if other is None or placement_problem(layer.placed.state, other) is not None:
            continue
        try:
            other_frame = section_frame(layer.placed.state, layer.placed.workspace, other)
            jobs.append((layer.key, layer.placed, other_frame, layer.placed.warp(other)))
        except (OSError, ValueError):
            continue
    traced_levels: dict[str, object] = {}
    left: dict[str, object] = {}
    drawn: set[int] = set()
    orientation = plan.pyramid.orientation
    width, height = orientation.file_size
    for key, placed, held_frame, held_warp in jobs:
        scale = np.diag([width / held_frame.file_size[0], height / held_frame.file_size[1], 1.0])
        grid = label_grid(placed.workspace.atlas, held_frame, held_warp)
        to_display = orientation.to_display @ scale @ grid.to_file(held_frame.file_size)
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


def _open_source(placed: Placed, record: SectionRecord) -> Source | Skipped:
    try:
        return Source.open(placed.workspace, record.id)
    except IMAGE_FAILURES as exc:
        return Skipped(record.id, f"the image cannot be read: {exc}")


def _section_bytes(source: Source) -> int:
    """One section's memory in flight."""
    if source.is_windowed:
        return VIEWER_ZIP.windowed_section_bytes
    pixels = source.file_size[0] * source.file_size[1]
    return max(VIEWER_ZIP.min_section_bytes, pixels * VIEWER_ZIP.bytes_per_file_px)


def write_viewer(stack: Placed, sections: Sequence[str], compare: Sequence[str]) -> Written:
    """Write the zip of *sections* (every section when empty), with each job folder in
    *compare* as a layer, and the page beside it; refused when no section's image can be read."""
    records = [r for r in stack.state.in_order() if not sections or r.id in sections]
    title = job_name(Path(stack.job.layout.folder))
    folder = stack.out / "viewer"
    path = folder / f"{safe_name(title)}.zip"
    layers = [Layer("final", title if compare else "Registration", stack)]
    layers += [compared(stack, item, number) for number, item in enumerate(compare, 1)]
    opened = executor.parallel_map(
        lambda record: _open_source(stack, record), records, cost=executor.Cost(cpu=0)
    )
    skipped = [item for item in opened if isinstance(item, Skipped)]
    sources = [
        (r, item) for r, item in zip(records, opened, strict=True) if isinstance(item, Source)
    ]
    if not sources:
        raise RefusedError(
            "no section's image could be read; each skipped section's reason is under skipped",
            skipped=[asdict(item) for item in skipped],
        )
    rgb = all(
        source.names == RGB_CHANNEL_NAMES
        and source.pages == 1
        and all(held == IntensityRange(0.0, 255.0) for held in source.ranges.values())
        for _record, source in sources
    )
    mode: ImageMode = "rgb" if rgb else "channels"
    plans = executor.parallel_map(
        lambda item: _plan(stack, item[1][0], item[1][1], f"{item[0]:03d}", mode),
        list(enumerate(sources)),
        cost=executor.Cost(cpu=0),
    )
    cost = sections_cost(max(_section_bytes(source) for _record, source in sources))
    ontology = ontology_of(stack.workspace.atlas)
    levels = detail_levels(ontology)
    borders = executor.parallel_map(
        lambda plan: _borders(plan, layers, ontology, levels), plans, cost=cost
    )
    channels = _channels(plans, mode)
    entries: list[dict[str, Any]] = []
    drawn: set[int] = set()
    unplaced: list[Skipped] = []
    stamp = time.localtime()[:6]
    jpegs = [0]
    folder.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb") as handle, zipfile.ZipFile(handle, "w", allowZip64=True) as zipped:

        def put(name: str, data: bytes) -> None:
            info = zipfile.ZipInfo(
                name, date_time=(stamp[0], stamp[1], stamp[2], stamp[3], stamp[4], stamp[5])
            )
            jpeg = name.endswith(".jpg")
            info.compress_type = zipfile.ZIP_STORED if jpeg else zipfile.ZIP_DEFLATED
            zipped.writestr(info, data)
            jpegs[0] += int(jpeg)

        for plan, traced in zip(plans, borders, strict=True):
            thumb = _tiles(put, plan, mode, cost)
            put(
                f"sections/{plan.key}/thumb.jpg",
                _jpeg(_look(thumb, channels, mode), VIEWER_ZIP.thumb_quality),
            )
            if traced.data is not None:
                put(f"sections/{plan.key}/borders.json", traced.data)
                drawn |= traced.drawn
            if traced.unplaced:
                unplaced.append(Skipped(plan.record.id, traced.unplaced))
            entries.append(_entry(plan, traced, mode))
        final, *others = layers
        label = "Before warp" if not others else f"{final.label}, before warp"
        shown = [final, Layer("linear", label, final.placed), *others]
        if not any("linear" in entry["layers"] for entry in entries):
            shown.pop(1)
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
            "image": {"mode": mode, "channels": channels},
            "levels": [{"key": lv.key, "label": lv.label, "depth": lv.depth} for lv in levels],
            "layers": [{"key": layer.key, "label": layer.label} for layer in shown],
            "regions": region_table(ontology, drawn),
            "sections": entries,
        }
        put("run.json", _compact(run))
    files = [path]
    page = Path(__file__).with_name(VIEWER_ZIP.page_source)
    if page.is_file():
        with atomic_file(folder / VIEWER_ZIP.page_file, "wb") as copied:
            copied.write(page.read_bytes())
        files.append(folder / VIEWER_ZIP.page_file)
    tiles = jpegs[0] - len(plans)
    return Written(
        path=path,
        message=f"{len(plans)} sections, {tiles} tiles",
        files=files,
        sections=[plan.record.id for plan in plans],
        skipped=skipped,
        facts=ViewerFacts(tiles=tiles, layers=[layer.key for layer in shown], unplaced=unplaced),
    )


def _tiles(
    put: Callable[[str, bytes], None], plan: Plan, mode: ImageMode, cost: executor.Cost
) -> np.ndarray:
    """Write *plan*'s tiles: its blocks a few at a time on the machine's cores, then the levels
    above from the whole image at the coarsest level a block makes; its image at the
    thumbnail's level."""
    pyramid = plan.pyramid
    thumb_level, top = pyramid.thumb_level(), pyramid.block_levels
    keep = min(top, thumb_level)
    quality = VIEWER_ZIP.tile_quality

    def encode(level: int, tiles: list[tuple[int, int, np.ndarray]]) -> Entries:
        found: Entries = []
        for col, row, planes in tiles:
            stem = f"sections/{plan.key}/tiles/{level}/{col}_{row}"
            if mode == "rgb":
                found.append((f"{stem}.jpg", _jpeg(as_bytes(planes), quality)))
            else:
                found += [
                    (f"{stem}_{c}.jpg", _jpeg(as_bytes(planes[c : c + 1]), quality))
                    for c in range(len(planes))
                ]
        return found

    width, height = pyramid.level_size(keep)
    whole = np.zeros((0, height, width), dtype=np.uint8)
    blocks = pyramid.blocks()
    batch = min(VIEWER_ZIP.max_workers, executor.workers_for(len(blocks), cost))
    for start in range(0, len(blocks), batch):
        made = executor.parallel_map(
            lambda at: block(plan.source, pyramid, at, keep, encode),
            blocks[start : start + batch],
            cost=cost,
        )
        for entries, x0, y0, part in made:
            for name, data in entries:
                put(name, data)
            if len(whole) == 0:
                whole = np.zeros((len(part), height, width), dtype=np.uint8)
            whole[:, y0 : y0 + part.shape[1], x0 : x0 + part.shape[2]] = part
    plan.source.release()
    thumb = whole
    planes = whole.astype(np.float32)
    for level in range(keep + 1, pyramid.count):
        planes = halve(planes)
        if level > top:
            cols, rows = pyramid.tiles(level)
            for name, data in encode(
                level, pyramid.cut(level, planes, (0, 0), range(cols), range(rows))
            ):
                put(name, data)
        if level == thumb_level:
            thumb = as_bytes(planes)
    return thumb


def _plan(placed: Placed, record: SectionRecord, source: Source, key: str, mode: ImageMode) -> Plan:
    workspace = placed.workspace
    um, _given = workspace.calibration(record.id)
    orientation = Orientation.of(source.file_size, int(record.rotation_deg), bool(record.flip))
    channels = workspace.section_channels(record.id)[1]
    return Plan(
        key=key,
        record=record,
        file=Path(workspace.image_path(record.id)).name,
        um_per_px=None if um is None else float(um),
        source=source,
        pyramid=Pyramid.of(orientation),
        limits=[] if mode == "rgb" else auto_limits(list(channels)),
    )


def _entry(plan: Plan, borders: Borders, mode: ImageMode) -> dict[str, Any]:
    """The section's entry of ``run.json``."""
    record = plan.record
    position = float(record.position_mm)
    entry: dict[str, Any] = {
        "key": plan.key,
        "id": record.id,
        "file": plan.file,
        "size": list(plan.pyramid.size),
        "levels": plan.pyramid.count,
        "um_per_px": plan.um_per_px,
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
        entry["channel_limits"] = [[round(lo, 2), round(hi, 2)] for lo, hi in plan.limits]
    return entry


def _channels(plans: list[Plan], mode: ImageMode) -> list[dict[str, Any]]:
    """Each channel's name, colour and limits (the sections' medians) in mode ``channels``."""
    if mode == "rgb":
        return []
    out: list[dict[str, Any]] = []
    for index, (name, _word, colour) in enumerate(channel_colors(list(plans[0].source.names))):
        held = [plan.limits[index] for plan in plans if index < len(plan.limits)]
        low = float(np.median([lo for lo, _hi in held])) if held else 0.0
        high = float(np.median([hi for _lo, hi in held])) if held else 255.0
        out.append({"name": name, "color": list(colour), "limits": [round(low, 2), round(high, 2)]})
    return out


def _look(planes: np.ndarray, channels: list[dict[str, Any]], mode: ImageMode) -> np.ndarray:
    """The thumbnail: *planes* at the thumbnail's long edge, in the default look."""
    _count, height, width = planes.shape
    scale = VIEWER_ZIP.thumb_long_edge_px / float(max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized: list[np.ndarray] = [
        cv2.resize(plane.astype(np.float32), size, interpolation=method) for plane in planes
    ]
    small = np.stack(resized)
    if mode == "rgb":
        return as_bytes(small)
    total = np.zeros((3, size[1], size[0]), dtype=np.float32)
    for plane, channel in zip(small, channels, strict=False):
        low, high = channel["limits"]
        stretched = np.clip((plane - low) / max(high - low, 1e-6), 0.0, 1.0)
        total += stretched[None] * np.asarray(channel["color"], dtype=np.float32)[:, None, None]
    return as_bytes(total)
