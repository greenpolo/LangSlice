"""A job as one ZIP the run viewer page opens: ``exports/viewer/<job name>.zip``.

The zip holds ``run.json`` (the job, its atlas, the detail levels, the layers, the regions and
each section), and per section, in stack order (``sections/000/``, ``001/`` ...), a thumbnail,
the image file at its own resolution as a deep-zoom pyramid of JPEG tiles
(:mod:`~langslice.job.exports.viewer_tiles`) and, for a placed section, its atlas region
borders as vector rings (:mod:`~langslice.job.exports.viewer_borders`). Everything of a section
is in its display pixels: the image file turned and flipped as LangSlice shows it. The layers
are the registration as it stands (``final``), the same without its warp (``linear``, for a
section with a warp) and the registration of each other job of the same images named in
``compare`` (``j1``, ``j2`` ...), matched by image file name. The JPEG entries are stored and
the JSON ones deflated, so the page reads each entry where it lies. The page itself is copied
beside the zip as ``index.html`` when the package holds it.
"""

from __future__ import annotations

import copy
import json
import math
import time
import zipfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import IO, Any, TypeVar

import cv2
import numpy as np

from langslice import __version__
from langslice.core.atlas.ontology import Ontology, ontology_of
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.pictures.layers import atlas_facts
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.channels import auto_limits, channel_colors
from langslice.core.sections.reading import RGB_CHANNEL_NAMES
from langslice.core.stack.section import SectionRecord
from langslice.job.exports.exporter import ExportGroup, Placed, Written
from langslice.job.exports.viewer_borders import (
    OUTLINES,
    DetailLevel,
    Traced,
    detail_levels,
    label_grid,
    trace,
)
from langslice.job.exports.viewer_tiles import (
    TILING,
    Block,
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
from langslice.runtime.files import atomic_file
from langslice.runtime.machine import io_threads

Result = TypeVar("Result")


@dataclass(frozen=True)
class ViewerZip:
    """The zip's fixed facts: ``run.json``'s format name and version, the folder under the
    exports and the page's file names (in the package, and beside the zip), the thumbnail's
    long edge, and the most blocks or tracings worked on at once (each holds a few tens of
    megabytes)."""

    format_name: str = "langslice-viewer"
    version: int = 2
    folder: str = "viewer"
    page_source: str = "viewer.html"
    page_file: str = "index.html"
    thumb_long_edge_px: int = 384
    max_workers: int = 4


VIEWER_ZIP = ViewerZip()


def job_name(folder: Path) -> str:
    """A job's name: its image folder's for a job beside its images, else its own folder's."""
    return (folder.parent if folder.name == JOB_DIRNAME else folder).name or "langslice"


@dataclass(frozen=True)
class Layer:
    """A layer of borders: its key, its label and the stack it is traced from."""

    key: str
    label: str
    placed: Placed
    by_file: dict[str, SectionRecord] = field(default_factory=dict[str, SectionRecord])


def _shared_atlas(placed: Placed) -> Callable[[str], Any]:
    held = placed.workspace

    def load(name: str) -> Any:
        return held.atlas if name == held.settings.atlas else held.atlas_loader(name)

    return load


def compared(placed: Placed, folder: str, number: int) -> Layer:
    """The job in *folder* as layer ``j<number>`` (``BAD_ARGUMENT`` for a folder that holds no
    job, or a job on another atlas or plane)."""
    from langslice.job.job import Job

    try:
        found = find(folder)
        spec = read_spec(found)
    except NoJob as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"compare: {exc}") from exc
    workspace = context(spec, found, atlas_loader=_shared_atlas(placed))
    job = Job.load(spec, workspace, folder=found, persist=False)
    with job.reading():
        state = copy.deepcopy(job.state)
    if state.atlas != placed.state.atlas or state.plane != placed.state.plane:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"compare: the job in {found} is on {state.atlas} {state.plane}, this one on "
            f"{placed.state.atlas} {placed.state.plane}; compare jobs on the same atlas",
        )
    by_file = {Path(workspace.image_path(item.id)).name: item for item in state.in_order()}
    return Layer(f"j{number}", job_name(found), Placed(job, workspace, state), by_file)


@dataclass
class Plan:
    """One section as it goes into the zip: its key, its pixels and pyramid, the work that
    traces its layers, and its record in ``run.json``."""

    key: str
    record: SectionRecord
    source: Source
    pyramid: Pyramid
    limits: list[tuple[float, float]]
    entry: dict[str, Any]
    tracings: list[tuple[str, Future[Traced]]] = field(
        default_factory=list[tuple[str, Future[Traced]]]
    )


def _trace_layer(
    layer: Layer,
    record: SectionRecord,
    ontology: Ontology,
    levels: list[DetailLevel],
    to_level0: np.ndarray,
    file_size: tuple[int, int],
    file_name: str,
    without_warp: bool,
) -> Callable[[], Traced] | None:
    """The work that traces *record*'s borders as *layer* places it (None when the layer does
    not place it); ``ValueError`` or ``OSError`` when its frame or warp cannot be read."""
    held = record if layer.key == "final" else layer.by_file.get(file_name)
    if held is None or placement_problem(layer.placed.state, held) is not None:
        return None
    workspace = layer.placed.workspace
    frame = section_frame(layer.placed.state, workspace, held)
    warp = None if without_warp else layer.placed.warp(held)[0]
    scale = np.diag([file_size[0] / frame.file_size[0], file_size[1] / frame.file_size[1], 1.0])
    atlas = workspace.atlas

    def work() -> Traced:
        grid = label_grid(atlas, frame, warp)
        return trace(ontology, grid, levels, to_level0 @ scale @ grid.to_file(frame.file_size))

    return work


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


@dataclass
class Archive:
    """The zip being written: JPEG entries stored, JSON entries deflated."""

    handle: zipfile.ZipFile
    stamp: tuple[int, int, int, int, int, int]
    jpegs: int = 0

    def put(self, name: str, data: bytes) -> None:
        """Write the entry *name*, stored for a JPEG, deflated for anything else."""
        jpeg = name.endswith(".jpg")
        info = zipfile.ZipInfo(name, date_time=self.stamp)
        info.compress_type = zipfile.ZIP_STORED if jpeg else zipfile.ZIP_DEFLATED
        self.handle.writestr(info, data)
        self.jpegs += int(jpeg)

    def put_json(self, name: str, value: Any) -> None:
        """Write *value* as compact JSON."""
        self.put(name, json.dumps(value, separators=(",", ":")).encode("ascii"))


@dataclass(frozen=True)
class Viewer:
    """The job as one ZIP for the run viewer page (see the module text).

    Attributes
    ----------
    sections
        The ids of the sections written (every section when empty).
    compare
        Other job folders of the same images, each a layer of borders, matched by file name.
    finest_um
        The level-0 pixel size asked for: the file is reduced by the power of two that brings
        its pixel nearest to it, never enlarged (None: the file's own pixels).
    quality
        The tiles' JPEG quality, 1 to 100.
    """

    name: str = "viewer"
    label: str = "Run viewer (.zip)"
    about: str = (
        "Opens in the LangSlice run viewer: each section deep-zoomable under its atlas "
        "borders, its warp included."
    )
    group: ExportGroup | None = ExportGroup.ANALYSE
    slow: str = "Every section's image is written at full resolution; a big slide takes minutes."
    sections: tuple[str, ...] = ()
    compare: tuple[str, ...] = ()
    finest_um: float | None = None
    quality: int = 88

    def _checked(self) -> list[str]:
        if not 1 <= int(self.quality) <= 100:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "quality is 1 to 100")
        if self.finest_um is not None and not (
            math.isfinite(float(self.finest_um)) and float(self.finest_um) > 0
        ):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "finest_um is a positive number")
        return [self.compare] if isinstance(self.compare, str) else [str(f) for f in self.compare]

    def _skip(self, um_per_px: float | None) -> int:
        if self.finest_um is None or um_per_px is None or um_per_px <= 0:
            return 0
        halvings = round(math.log2(float(self.finest_um) / um_per_px))
        return int(min(TILING.max_skip, max(0, halvings)))

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the zip and the page beside it (``PRECONDITION`` when no section's image can
        be read)."""
        started = time.perf_counter()
        folders = self._checked()
        chosen = set(self.sections)
        records = [r for r in placed.state.in_order() if not chosen or r.id in chosen]
        title = job_name(Path(placed.job.layout.folder))
        folder = out / VIEWER_ZIP.folder
        path = folder / f"{safe_name(title)}.zip"
        if not placed.persist:
            return Written(path=str(path), sections=[r.id for r in records], written=False)
        layers = [Layer("final", title if folders else "Registration", placed)]
        layers += [compared(placed, item, number) for number, item in enumerate(folders, 1)]
        skipped: list[dict[str, str]] = []
        sources: list[tuple[SectionRecord, Source]] = []
        for record in records:
            try:
                sources.append((record, Source.open(placed.workspace, record.id)))
            except IMAGE_FAILURES as exc:
                skipped.append({"id": record.id, "reason": f"the image cannot be read: {exc}"})
        if not sources:
            raise RefusedError(
                RefusalCode.PRECONDITION,
                "no section's image could be read; each skipped section's reason is under skipped",
                skipped=skipped,
            )
        workers = max(1, min(VIEWER_ZIP.max_workers, io_threads()))
        with (
            ThreadPoolExecutor(workers, thread_name_prefix="langslice-viewer") as pool,
            atomic_file(path, "wb") as handle,
        ):
            facts = self._write_zip(placed, layers, sources, handle, pool, workers)
        page = Path(__file__).with_name(VIEWER_ZIP.page_source)
        files = [(str(path), "viewer_zip")]
        if page.is_file():
            target = folder / VIEWER_ZIP.page_file
            with atomic_file(target, "wb") as copied:
                copied.write(page.read_bytes())
            files.append((str(target), "viewer_page"))
        written = [r.id for r, _source in sources]
        return Written(
            path=str(path),
            message=f"{len(written)} sections, {facts['tiles']} tiles",
            files=files,
            sections=written,
            skipped=skipped,
            seconds=time.perf_counter() - started,
            facts=facts,
        )

    def _write_zip(
        self,
        placed: Placed,
        layers: list[Layer],
        sources: list[tuple[SectionRecord, Source]],
        handle: IO[bytes],
        pool: ThreadPoolExecutor,
        workers: int,
    ) -> dict[str, Any]:
        workspace = placed.workspace
        ontology = ontology_of(workspace.atlas)
        levels = detail_levels(ontology)
        rgb = all(
            source.names == RGB_CHANNEL_NAMES
            and source.pages == 1
            and all(held.dtype == "uint8" for held in source.ranges.values())
            for _record, source in sources
        )
        plans: list[Plan] = []
        unplaced: list[dict[str, str]] = []
        for index, (record, source) in enumerate(sources):
            plan = self._plan(placed, record, source, f"{index:03d}", rgb)
            reason = self._start_tracing(plan, layers, ontology, levels, pool)
            if reason:
                unplaced.append({"id": record.id, "reason": reason})
            plans.append(plan)
        channels = self._channels(plans, rgb)
        drawn: set[int] = set()
        stamp = time.localtime()[:6]
        with zipfile.ZipFile(handle, "w", allowZip64=True) as zipped:
            archive = Archive(zipped, (stamp[0], stamp[1], stamp[2], stamp[3], stamp[4], stamp[5]))
            for plan in plans:
                thumb = self._tiles(archive, plan, rgb, pool, workers)
                archive.put(
                    f"sections/{plan.key}/thumb.jpg", _jpeg(self._look(thumb, channels, rgb), 92)
                )
                borders = self._borders(plan)
                if borders is not None:
                    archive.put_json(f"sections/{plan.key}/borders.json", borders[0])
                    drawn |= borders[1]
            listed = {key for plan in plans for key in plan.entry["layers"]}
            run = {
                "format": VIEWER_ZIP.format_name,
                "version": VIEWER_ZIP.version,
                "title": job_name(Path(placed.job.layout.folder)),
                "created": datetime.now().astimezone().isoformat(timespec="seconds"),
                "langslice": __version__,
                "atlas": {
                    "name": atlas_facts(workspace.atlas)["name"],
                    "resolution_um": atlas_facts(workspace.atlas)["resolution_um"],
                },
                "plane": str(placed.state.plane),
                "tile": {"size": TILING.size_px, "overlap": TILING.overlap_px, "format": "jpg"},
                "image": {"mode": "rgb" if rgb else "channels", "channels": channels},
                "levels": [
                    {"key": level.key, "label": level.label, "depth": level.depth}
                    for level in levels
                ],
                "layers": [
                    {"key": layer.key, "label": layer.label}
                    for layer in self._run_layers(layers, listed)
                ],
                "regions": region_table(ontology, drawn),
                "sections": [plan.entry for plan in plans],
            }
            archive.put_json("run.json", run)
        return {
            "tiles": archive.jpegs - len(plans),
            "layers": [layer.key for layer in self._run_layers(layers, listed)],
            "unplaced": unplaced,
        }

    @staticmethod
    def _run_layers(layers: list[Layer], listed: set[str]) -> list[Layer]:
        final, *others = layers
        label = "Before warp" if not others else f"{final.label}, before warp"
        linear = Layer("linear", label, final.placed)
        return [final, *([linear] if "linear" in listed else []), *others]

    def _plan(
        self, placed: Placed, record: SectionRecord, source: Source, key: str, rgb: bool
    ) -> Plan:
        workspace = placed.workspace
        um, _source = workspace.calibration(record.id)
        orientation = Orientation.of(source.file_size, int(record.rotation_deg), bool(record.flip))
        skip = self._skip(um)
        pyramid = Pyramid.of(orientation, skip)
        limits = [] if rgb else auto_limits(list(workspace.section_channels(record.id)[1]))
        position = float(record.position_mm)
        entry: dict[str, Any] = {
            "key": key,
            "id": record.id,
            "file": Path(workspace.image_path(record.id)).name,
            "size": list(pyramid.size),
            "levels": pyramid.count,
            "um_per_px": None if um is None else float(um) * (1 << skip),
            "position_mm": position if math.isfinite(position) else None,
            "pitch_deg": float(record.pitch_deg),
            "yaw_deg": float(record.yaw_deg),
            "rotation_deg": int(record.rotation_deg),
            "flip": bool(record.flip),
            "stage": "unplaced",
            "layers": [],
            "damage": record.damage_note,
        }
        if not rgb:
            entry["channel_limits"] = [[round(lo, 2), round(hi, 2)] for lo, hi in limits]
        return Plan(key, record, source, pyramid, limits, entry)

    @staticmethod
    def _start_tracing(
        plan: Plan,
        layers: list[Layer],
        ontology: Ontology,
        levels: list[DetailLevel],
        pool: ThreadPoolExecutor,
    ) -> str:
        """Submit the tracing of each layer that places *plan*'s section; why its own
        registration places it nowhere ("" when it does)."""
        record, pyramid = plan.record, plan.pyramid
        unit = 1.0 / (1 << pyramid.skip)
        to_level0 = np.diag([unit, unit, 1.0]) @ pyramid.orientation.to_display
        file_size = pyramid.orientation.file_size
        name = str(plan.entry["file"])
        final = layers[0]
        problem = placement_problem(final.placed.state, record)
        if problem is not None:
            return problem
        try:
            own = _trace_layer(final, record, ontology, levels, to_level0, file_size, name, False)
            warp = final.placed.warp(record)[0]
            plain = (
                None
                if warp is None
                else _trace_layer(final, record, ontology, levels, to_level0, file_size, name, True)
            )
        except (OSError, ValueError) as exc:
            return str(exc)
        stage = (
            "warped"
            if warp is not None
            else "linear"
            if record.transform is not None
            else "positioned"
        )
        plan.entry["stage"] = stage
        works: list[tuple[str, Callable[[], Traced] | None]] = [("final", own), ("linear", plain)]
        for layer in layers[1:]:
            try:
                works.append(
                    (
                        layer.key,
                        _trace_layer(
                            layer, record, ontology, levels, to_level0, file_size, name, False
                        ),
                    )
                )
            except (OSError, ValueError):
                continue
        for key, work in works:
            if work is not None:
                plan.tracings.append((key, pool.submit(work)))
        plan.entry["layers"] = [key for key, _work in plan.tracings]
        return ""

    def _channels(self, plans: list[Plan], rgb: bool) -> list[dict[str, Any]]:
        if rgb:
            return []
        names = list(plans[0].source.names)
        colours = channel_colors(names)
        out: list[dict[str, Any]] = []
        for index, (name, _word, colour) in enumerate(colours):
            held = [plan.limits[index] for plan in plans if index < len(plan.limits)]
            low = float(np.median([lo for lo, _hi in held])) if held else 0.0
            high = float(np.median([hi for _lo, hi in held])) if held else 255.0
            out.append(
                {"name": name, "color": list(colour), "limits": [round(low, 2), round(high, 2)]}
            )
        return out

    def _tiles(
        self,
        archive: Archive,
        plan: Plan,
        rgb: bool,
        pool: ThreadPoolExecutor,
        workers: int,
    ) -> np.ndarray:
        """Write *plan*'s tiles; its image at the thumbnail's level."""
        pyramid, key, quality = plan.pyramid, plan.key, int(self.quality)

        def encode(level: int, col: int, row: int, planes: np.ndarray) -> list[tuple[str, bytes]]:
            stem = f"sections/{key}/tiles/{level}/{col}_{row}"
            if rgb:
                return [(f"{stem}.jpg", _jpeg(as_bytes(planes), quality))]
            return [
                (f"{stem}_{channel}.jpg", _jpeg(as_bytes(planes[channel : channel + 1]), quality))
                for channel in range(planes.shape[0])
            ]

        top = pyramid.block_levels
        thumb_level = pyramid.thumb_level(VIEWER_ZIP.thumb_long_edge_px)
        keep_from = min(top, thumb_level)
        whole: dict[int, np.ndarray] = {}
        calls = [
            partial(block, plan.source, pyramid, at, keep_from, encode) for at in pyramid.blocks()
        ]
        done: Block
        for done in _ordered(pool, calls, 2 * workers):
            for name, data in done.entries:
                archive.put(name, data)
            for level, (x0, y0, part) in done.kept.items():
                if level not in whole:
                    width, height = pyramid.level_size(level)
                    whole[level] = np.zeros((part.shape[0], height, width), dtype=np.uint8)
                whole[level][:, y0 : y0 + part.shape[1], x0 : x0 + part.shape[2]] = part
        thumb_source = whole.get(thumb_level)
        for level, planes, entries in upper_levels(pyramid, whole[top], encode):
            for name, data in entries:
                archive.put(name, data)
            if level == thumb_level:
                thumb_source = as_bytes(planes)
        assert thumb_source is not None
        return thumb_source

    @staticmethod
    def _look(planes: np.ndarray, channels: list[dict[str, Any]], rgb: bool) -> np.ndarray:
        """The thumbnail: *planes* at :data:`VIEWER_ZIP`'s long edge, in the default look."""
        _count, height, width = planes.shape
        scale = VIEWER_ZIP.thumb_long_edge_px / float(max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        small = np.stack(
            [cv2.resize(plane.astype(np.float32), size, interpolation=method) for plane in planes]
        )
        if rgb:
            return as_bytes(small)
        total = np.zeros((3, size[1], size[0]), dtype=np.float32)
        for plane, channel in zip(small, channels, strict=False):
            low, high = channel["limits"]
            stretched = np.clip((plane - low) / max(high - low, 1e-6), 0.0, 1.0)
            total += stretched[None] * np.asarray(channel["color"], dtype=np.float32)[:, None, None]
        return as_bytes(total)

    @staticmethod
    def _borders(plan: Plan) -> tuple[dict[str, Any], set[int]] | None:
        if not plan.tracings:
            return None
        drawn: set[int] = set()
        layers: dict[str, Any] = {}
        left: dict[str, Any] = {}
        for key, future in plan.tracings:
            traced = future.result()
            layers[key] = traced.levels
            left[key] = traced.left
            drawn |= traced.drawn
        return {"unit": OUTLINES.unit, "layers": layers, "left": left}, drawn


def region_table(ontology: Ontology, drawn: Iterable[int]) -> dict[str, list[Any]]:
    """``run.json``'s regions: every id drawn and every region above it."""
    held: set[int] = set()
    for sid in drawn:
        held.add(sid)
        held.update(ontology.ancestors(sid))
    return {
        str(sid): [
            ontology.acronym[sid],
            ontology.name[sid],
            list(ontology.colour[sid]),
            int(ontology.parent.get(sid, 0)),
            int(ontology.depth[sid]),
        ]
        for sid in sorted(held)
    }
