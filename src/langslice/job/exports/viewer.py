"""A job as one ZIP the run viewer page opens, ``exports/viewer/<job name>.zip``, with the page
beside it (``docs/reference/file_formats.md``): per section its image as deep-zoom JPEG tiles
and its atlas borders as rings in display pixels, for each layer (the registration, the same
before its warp, and each job in ``compare``)."""

from __future__ import annotations

import copy
import json
import math
import time
import zipfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import IO, Any, Literal, TypeVar

import cv2
import numpy as np

from langslice import __version__
from langslice.core.atlas.detail import RING_UNIT_PX, DetailLevel, detail_levels, region_table
from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.refusal import RefusedError
from langslice.core.sections.channels import auto_limits, channel_colors
from langslice.core.sections.reading import RGB_CHANNEL_NAMES
from langslice.core.space import atlas_facts
from langslice.core.stack.section import SectionRecord
from langslice.job.exports.outlines import label_grid, trace
from langslice.job.exports.placed import Placed, Skipped, ViewerFacts, Written, sections_cost
from langslice.job.exports.viewer_tiles import (
    TILING,
    Block,
    Encode,
    Orientation,
    Pyramid,
    Source,
    as_bytes,
    block,
    upper_levels,
)
from langslice.job.folder.layout import JOB_DIRNAME
from langslice.job.folder.opening import NoJob, context, find, read_spec
from langslice.job.project import safe_name
from langslice.runtime import executor
from langslice.runtime.files import atomic_file

Result = TypeVar("Result")
Stage = Literal["warped", "linear", "positioned", "unplaced"]
ImageMode = Literal["rgb", "channels"]


@dataclass(frozen=True)
class ViewerZip:
    """The zip's fixed facts: ``run.json``'s format and version, its folder, the page's file
    (in the package and beside the zip), the thumbnail's long edge, the JPEG qualities, the
    threads at most, and a section's memory in flight for :func:`sections_cost`."""

    format_name: str = "langslice-viewer"
    version: int = 2
    folder: str = "viewer"
    page_source: str = "viewer.html"
    page_file: str = "index.html"
    thumb_long_edge_px: int = 384
    tile_quality: int = 88
    thumb_quality: int = 92
    max_workers: int = 4
    bytes_per_file_px: int = 24
    min_section_bytes: int = 64 * 1024 * 1024
    windowed_section_bytes: int = 256 * 1024 * 1024


VIEWER_ZIP = ViewerZip()


def job_name(folder: Path) -> str:
    """A job's name: its image folder's for a job beside its images, else its own folder's."""
    return (folder.parent if folder.name == JOB_DIRNAME else folder).name or "langslice"


@dataclass(frozen=True)
class Layer:
    """A layer of borders: its key, its label, the stack it is traced from and, for another
    job's, its sections by image file name."""

    key: str
    label: str
    placed: Placed
    by_file: dict[str, SectionRecord] = field(default_factory=dict[str, SectionRecord])


def compared(placed: Placed, folder: str, number: int) -> Layer:
    """The job in *folder* as layer ``j<number>``; refused for a folder without a job, or a
    job on another atlas or plane."""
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
    """One section as it goes into the zip."""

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
    record, orientation = plan.record, plan.pyramid.orientation
    final = layers[0]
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
    traced_levels: dict[str, Any] = {}
    left: dict[str, Any] = {}
    drawn: set[int] = set()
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


def _ordered(
    pool: ThreadPoolExecutor, calls: Iterable[Callable[[], Result]], ahead: int
) -> Iterator[Result]:
    """Each call's result in order, at most *ahead* calls submitted and not yet taken."""
    pending: deque[Future[Result]] = deque()
    for call in calls:
        pending.append(pool.submit(call))
        if len(pending) >= ahead:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _jpeg(planes: np.ndarray, quality: int) -> bytes:
    shown = (
        planes[0] if planes.shape[0] == 1 else np.ascontiguousarray(planes[::-1].transpose(1, 2, 0))
    )
    done, encoded = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not done:
        raise ValueError("a tile could not be encoded as JPEG")
    return encoded.tobytes()


def _section_bytes(source: Source) -> int:
    """One section's memory in flight."""
    if source.is_windowed:
        return VIEWER_ZIP.windowed_section_bytes
    pixels = source.file_size[0] * source.file_size[1]
    return max(VIEWER_ZIP.min_section_bytes, pixels * VIEWER_ZIP.bytes_per_file_px)


def _open_source(placed: Placed, record: SectionRecord) -> Source | Skipped:
    try:
        return Source.open(placed.workspace, record.id)
    except IMAGE_FAILURES as exc:
        return Skipped(record.id, f"the image cannot be read: {exc}")


@dataclass
class Archive:
    """The zip being written: JPEG entries stored, JSON entries deflated."""

    handle: zipfile.ZipFile
    stamp: tuple[int, int, int, int, int, int]
    jpegs: int = 0

    def put(self, name: str, data: bytes) -> None:
        """Write the entry *name*."""
        jpeg = name.endswith(".jpg")
        info = zipfile.ZipInfo(name, date_time=self.stamp)
        info.compress_type = zipfile.ZIP_STORED if jpeg else zipfile.ZIP_DEFLATED
        self.handle.writestr(info, data)
        self.jpegs += int(jpeg)


def write_viewer(stack: Placed, sections: Sequence[str], compare: Sequence[str]) -> Written:
    """Write the zip of *sections* (every section when empty), with each job folder in
    *compare* as a layer, and the page beside it; refused when no section's image can be read."""
    chosen = set(sections)
    records = [r for r in stack.state.in_order() if not chosen or r.id in chosen]
    title = job_name(Path(stack.job.layout.folder))
    folder = stack.out / VIEWER_ZIP.folder
    path = folder / f"{safe_name(title)}.zip"
    layers = [Layer("final", title if compare else "Registration", stack)]
    layers += [compared(stack, item, number) for number, item in enumerate(compare, 1)]
    opened = executor.map(partial(_open_source, stack), records, cost=executor.Cost(cpu=0))
    skipped = [item for item in opened if isinstance(item, Skipped)]
    sources = [
        (record, item)
        for record, item in zip(records, opened, strict=True)
        if isinstance(item, Source)
    ]
    if not sources:
        raise RefusedError(
            "no section's image could be read; each skipped section's reason is under skipped",
            skipped=[asdict(item) for item in skipped],
        )
    mode: ImageMode = (
        "rgb"
        if all(
            source.names == RGB_CHANNEL_NAMES
            and source.pages == 1
            and all(held.dtype == "uint8" for held in source.ranges.values())
            for _record, source in sources
        )
        else "channels"
    )
    plans = executor.map(
        lambda item: _plan(stack, item[1][0], item[1][1], f"{item[0]:03d}", mode),
        list(enumerate(sources)),
        cost=executor.Cost(cpu=0),
    )
    cost = sections_cost(max(_section_bytes(source) for _record, source in sources))
    items = max(len(plans), max(len(plan.pyramid.blocks()) for plan in plans))
    workers = min(VIEWER_ZIP.max_workers, executor.workers_for(items, cost))
    folder.mkdir(parents=True, exist_ok=True)
    with (
        executor.turns(executor.Cost(cpu=workers)),
        ThreadPoolExecutor(workers, thread_name_prefix="langslice-viewer") as pool,
        atomic_file(path, "wb") as handle,
    ):
        facts = _write_zip(stack, layers, plans, mode, handle, pool, workers)
    page = Path(__file__).with_name(VIEWER_ZIP.page_source)
    files = [path]
    if page.is_file():
        target = folder / VIEWER_ZIP.page_file
        with atomic_file(target, "wb") as copied:
            copied.write(page.read_bytes())
        files.append(target)
    return Written(
        path=path,
        message=f"{len(plans)} sections, {facts.tiles} tiles",
        files=files,
        sections=[plan.record.id for plan in plans],
        skipped=skipped,
        facts=facts,
    )


def _write_zip(
    placed: Placed,
    layers: list[Layer],
    plans: list[Plan],
    mode: ImageMode,
    handle: IO[bytes],
    pool: ThreadPoolExecutor,
    workers: int,
) -> ViewerFacts:
    """Every section's tiles, thumbnail and borders, then ``run.json``: the borders and every
    section's blocks made on *pool*, written in order as they come."""
    ontology = ontology_of(placed.workspace.atlas)
    levels = detail_levels(ontology)
    channels = _channels(plans, mode)
    borders = [pool.submit(_borders, plan, layers, ontology, levels) for plan in plans]
    encoders = {plan.key: _tile_encoder(plan.key, mode) for plan in plans}
    blocks = _ordered(
        pool,
        (
            partial(block, plan.source, plan.pyramid, at, _keep_from(plan), encoders[plan.key])
            for plan in plans
            for at in plan.pyramid.blocks()
        ),
        workers,
    )
    drawn: set[int] = set()
    unplaced: list[Skipped] = []
    entries: list[dict[str, Any]] = []
    stamp = time.localtime()[:6]
    with zipfile.ZipFile(handle, "w", allowZip64=True) as zipped:
        archive = Archive(zipped, (stamp[0], stamp[1], stamp[2], stamp[3], stamp[4], stamp[5]))
        for plan, held in zip(plans, borders, strict=True):
            thumb = _tiles(archive, plan, blocks, encoders[plan.key])
            archive.put(
                f"sections/{plan.key}/thumb.jpg",
                _jpeg(_look(thumb, channels, mode), VIEWER_ZIP.thumb_quality),
            )
            traced = held.result()
            if traced.data is not None:
                archive.put(f"sections/{plan.key}/borders.json", traced.data)
                drawn |= traced.drawn
            if traced.unplaced:
                unplaced.append(Skipped(plan.record.id, traced.unplaced))
            entries.append(_entry(plan, traced, mode))
        listed = {key for entry in entries for key in entry["layers"]}
        shown = _run_layers(layers, listed)
        facts = atlas_facts(placed.workspace.atlas)
        run = {
            "format": VIEWER_ZIP.format_name,
            "version": VIEWER_ZIP.version,
            "title": job_name(Path(placed.job.layout.folder)),
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "langslice": __version__,
            "atlas": {"name": facts.name, "resolution_um": list(facts.resolution_um)},
            "plane": str(placed.state.plane),
            "tile": {"size": TILING.size_px, "overlap": TILING.overlap_px, "format": "jpg"},
            "image": {"mode": mode, "channels": channels},
            "levels": [
                {"key": level.key, "label": level.label, "depth": level.depth} for level in levels
            ],
            "layers": [{"key": layer.key, "label": layer.label} for layer in shown],
            "regions": region_table(ontology, drawn),
            "sections": entries,
        }
        archive.put("run.json", _compact(run))
    return ViewerFacts(
        tiles=archive.jpegs - len(plans),
        layers=[layer.key for layer in shown],
        unplaced=unplaced,
    )


def _keep_from(plan: Plan) -> int:
    pyramid = plan.pyramid
    return min(pyramid.block_levels, pyramid.thumb_level(VIEWER_ZIP.thumb_long_edge_px))


def _tiles(archive: Archive, plan: Plan, blocks: Iterator[Block], encode: Encode) -> np.ndarray:
    """Write *plan*'s tiles from its blocks, the next ones of *blocks*, and the levels above;
    its image at the thumbnail's level."""
    pyramid = plan.pyramid
    thumb_level = pyramid.thumb_level(VIEWER_ZIP.thumb_long_edge_px)
    whole: dict[int, np.ndarray] = {}
    for _at in pyramid.blocks():
        done = next(blocks)
        for name, data in done.entries:
            archive.put(name, data)
        for level, (x0, y0, part) in done.kept.items():
            if level not in whole:
                width, height = pyramid.level_size(level)
                whole[level] = np.zeros((part.shape[0], height, width), dtype=np.uint8)
            whole[level][:, y0 : y0 + part.shape[1], x0 : x0 + part.shape[2]] = part
    plan.source.release()
    thumb = whole.get(thumb_level)
    for level, planes, entries in upper_levels(pyramid, whole[pyramid.block_levels], encode):
        for name, data in entries:
            archive.put(name, data)
        if level == thumb_level:
            thumb = as_bytes(planes)
    if thumb is None:
        raise ValueError(f"{plan.record.id}: no level at the thumbnail's size")
    return thumb


def _run_layers(layers: list[Layer], listed: set[str]) -> list[Layer]:
    final, *others = layers
    label = "Before warp" if not others else f"{final.label}, before warp"
    linear = Layer("linear", label, final.placed)
    return [final, *([linear] if "linear" in listed else []), *others]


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
    if mode == "rgb":
        return []
    out: list[dict[str, Any]] = []
    for index, (name, _word, colour) in enumerate(channel_colors(list(plans[0].source.names))):
        held = [plan.limits[index] for plan in plans if index < len(plan.limits)]
        low = float(np.median([lo for lo, _hi in held])) if held else 0.0
        high = float(np.median([hi for _lo, hi in held])) if held else 255.0
        out.append({"name": name, "color": list(colour), "limits": [round(low, 2), round(high, 2)]})
    return out


def _tile_encoder(key: str, mode: ImageMode) -> Encode:
    quality = VIEWER_ZIP.tile_quality

    def encode(level: int, col: int, row: int, planes: np.ndarray) -> list[tuple[str, bytes]]:
        stem = f"sections/{key}/tiles/{level}/{col}_{row}"
        if mode == "rgb":
            return [(f"{stem}.jpg", _jpeg(as_bytes(planes), quality))]
        return [
            (f"{stem}_{channel}.jpg", _jpeg(as_bytes(planes[channel : channel + 1]), quality))
            for channel in range(planes.shape[0])
        ]

    return encode


def _look(planes: np.ndarray, channels: list[dict[str, Any]], mode: ImageMode) -> np.ndarray:
    """The thumbnail: *planes* at the thumbnail's long edge, in the default look."""
    _count, height, width = planes.shape
    scale = VIEWER_ZIP.thumb_long_edge_px / float(max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = np.stack(
        [cv2.resize(plane.astype(np.float32), size, interpolation=method) for plane in planes]
    )
    if mode == "rgb":
        return as_bytes(small)
    total = np.zeros((3, size[1], size[0]), dtype=np.float32)
    for plane, channel in zip(small, channels, strict=False):
        low, high = channel["limits"]
        stretched = np.clip((plane - low) / max(high - low, 1e-6), 0.0, 1.0)
        total += stretched[None] * np.asarray(channel["color"], dtype=np.float32)[:, None, None]
    return as_bytes(total)
