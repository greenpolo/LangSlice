"""A job's sections with their atlas label images, as OME-Zarr that napari opens.

``exports/napari/<name>.ome.zarr`` (``<name>`` as for ``sections/<name>/``) is one OME-Zarr
0.4 image (Zarr v2, Blosc-compressed, ``/`` chunk keys): the section's image file as stored
(its channels, the file's own sample type), with one label image, ``labels/regions``: each
atlas region on each hemisphere (the animal's) is one value, 1 up in the order of the atlas
ids, left before right (uint16, uint32 past 65,535 values; 0 outside the atlas). Its
``image-label`` metadata gives each value the region's atlas colour and the properties ``id``
(the atlas id), ``acronym``, ``name`` and ``hemisphere``, which napari shows for the pixel
under the pointer, and ``index`` (the value again: napari matches a label to its row of
properties by that column). The values are small on purpose: napari colours a label image
whose values reach the Allen atlas's ids (up to 614,454,277) only with numba installed. The
atlas id of every pixel is the ``id`` of its value; the region maps (``labels.tif``) hold the
ids themselves.

The image and its label image share one grid: the file's own pixels while its long edge is
at most :attr:`NapariGrid.max_long_edge_px`, else the file halved until it is (a large slide
at a lower pyramid level; ``facts["downsample"]`` names each). Below it, levels each half the
size of the one above, image levels by 2x2 means and label levels by taking every second pixel,
with ``scale`` in micrometres and the ``translation`` that places each level's pixel centres.

Sections are written several at a time, as many as fit :class:`NapariWork`'s share of the
machine's memory, each store chunk by chunk (see :func:`_write_levels`).

napari opens it with the napari-ome-zarr plugin: drag the ``.ome.zarr`` folder onto the
window. The label layer opens hidden; show it in the layer list.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

import langslice
from langslice.core.atlas.ontology import ontology_of
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.maps.section_maps import placement_problem, section_frame, section_maps
from langslice.core.sections.native import file_size as header_size
from langslice.core.sections.native import read_region
from langslice.job.exports.exporter import ExportGroup, Placed, Progress, Written, nothing_placed
from langslice.job.exports.region_outlines import SIDES, left_of
from langslice.runtime import executor
from langslice.runtime.files import remove_tree
from langslice.runtime.machine import GIB, cpu_cores, machine_memory_gib, sharers

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord

NAPARI_FOLDER = "napari"
STORE_SUFFIX = ".ome.zarr"
OME_ZARR_VERSION = "0.4"
REGIONS_LABEL = "regions"
CHANNEL_COLOURS = {"red": "FF0000", "green": "00FF00", "blue": "0000FF", "gray": "FFFFFF"}
OTHER_COLOURS = ("00FFFF", "FF00FF", "FFFF00", "FFFFFF", "FF0000", "00FF00", "0000FF")


@dataclass(frozen=True)
class NapariGrid:
    """The grid a section is written on (see the module text): at most ``max_long_edge_px``
    pixels on its long edge, levels down to ``min_level_edge_px``, stored in chunks of
    ``chunk_px`` pixels a side, and the image's display range between the
    ``window_percentiles`` of its samples (for samples wider than 8 bits)."""

    max_long_edge_px: int = 8192
    min_level_edge_px: int = 512
    chunk_px: int = 1024
    window_percentiles: tuple[float, float] = (0.5, 99.5)


GRID = NapariGrid()


@dataclass(frozen=True)
class NapariWork:
    """How many sections are written at once: a section holds about ``bytes_per_grid_px`` bytes
    for each pixel of its grid (the maps, the numbering, the image and its levels) or
    ``bytes_per_file_px`` for each pixel of its file (decoded whole), whichever is more, and the
    sections written at once take at most ``memory_fraction`` of this process's share of the
    machine's memory."""

    bytes_per_grid_px: int = 100
    bytes_per_file_px: int = 8
    memory_fraction: float = 0.5


WORK = NapariWork()


@dataclass(frozen=True)
class SectionImage:
    """A section's image file on its export grid: ``channels`` ``(c, rows, cols)`` in the
    file's sample type, their ``names``, and ``downsample`` file pixels per grid pixel."""

    channels: np.ndarray
    names: tuple[str, ...]
    downsample: int


def grid_size(file_size: tuple[int, int]) -> tuple[tuple[int, int], int]:
    """The export grid's ``(width, height)`` for a file of *file_size*, and its downsample."""
    factor = 1
    while max(file_size) / factor > GRID.max_long_edge_px:
        factor *= 2
    width, height = (math.ceil(edge / factor) for edge in file_size)
    return (width, height), factor


def _planes(pages: list[np.ndarray], names: tuple[str, ...]) -> list[np.ndarray]:
    """The file's channels as 2-D planes: a colour page's red, green and blue (one plane when
    LangSlice reads it as ``gray``), each page of a multi-page file."""
    if len(pages) == 1 and pages[0].ndim == 3:
        page = pages[0]
        count = 1 if names == ("gray",) else min(3, page.shape[-1])
        return [page[..., index] for index in range(count)]
    return [page if page.ndim == 2 else page[..., :3].mean(axis=-1) for page in pages]


def _resized(plane: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """*plane* at *size* ``(width, height)`` by area averaging, in a sample type OpenCV resizes."""
    if plane.dtype == np.bool_:
        plane = plane.astype(np.uint8) * 255
    elif plane.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        plane = plane.astype(np.float32)
    if (plane.shape[1], plane.shape[0]) == size:
        return np.ascontiguousarray(plane)
    return cv2.resize(plane, size, interpolation=cv2.INTER_AREA)


def section_image(
    placed: Placed, record: SectionRecord, file_size: tuple[int, int]
) -> SectionImage:
    """The section's image file on its export grid (:func:`grid_size`)."""
    size, factor = grid_size(file_size)
    path = placed.workspace.image_path(record.id)
    region = read_region(path, (0, 0, file_size[0], file_size[1]), factor)
    known = tuple(placed.workspace.channel_names(record.id))
    planes = [_resized(plane, size) for plane in _planes(region.pages, known)]
    names = known if len(known) == len(planes) else tuple(f"ch{i + 1}" for i in range(len(planes)))
    return SectionImage(np.stack(planes), names, factor)


def _halved_image(channels: np.ndarray) -> np.ndarray:
    """Each channel's 2x2 means (an odd last row or column left out), in its sample type, whole
    numbers rounded half to even."""
    rows, cols = channels.shape[1] // 2, channels.shape[2] // 2
    cut = channels[:, : 2 * rows, : 2 * cols]
    integer = np.issubdtype(channels.dtype, np.integer)
    if integer and channels.dtype.itemsize <= 2:
        return _halved_small_integers(cut)
    means = cut.reshape(len(channels), rows, 2, cols, 2).mean(axis=(2, 4), dtype=np.float64)
    if integer:
        means = np.rint(means)
    return means.astype(channels.dtype)


def _halved_small_integers(cut: np.ndarray) -> np.ndarray:
    """:func:`_halved_image` of samples of at most 16 bits, from each block's integer sum: a
    quarter of it rounds up at a remainder of 3, and at 2 when the quotient is odd (so the
    result is even), all in one pass of integers instead of a float mean."""
    wide = np.uint16 if cut.dtype == np.uint8 else np.int32
    total = np.add(cut[:, 0::2, 0::2], cut[:, 0::2, 1::2], dtype=wide)
    total += cut[:, 1::2, 0::2]
    total += cut[:, 1::2, 1::2]
    total += (total >> 2) & 1
    total += 1
    total >>= 2
    return total.astype(cut.dtype)


def _levels(base: np.ndarray, halve: Any) -> list[np.ndarray]:
    """*base* ``(c, rows, cols)`` and each level half the one above, down to
    :attr:`NapariGrid.min_level_edge_px`."""
    levels = [base]
    while max(levels[-1].shape[1:]) > GRID.min_level_edge_px and min(levels[-1].shape[1:]) > 1:
        levels.append(halve(levels[-1]))
    return levels


def _multiscales(
    name: str, count: int, um_per_px: float, *, centred_levels: bool
) -> list[dict[str, Any]]:
    """The ``multiscales`` of *count* levels on axes ``(c, y, x)``; *centred_levels*: a level's
    pixel is the mean of the pixels under it (else the top left one's sample)."""
    datasets: list[dict[str, Any]] = []
    for level in range(count):
        spacing = um_per_px * 2**level
        shift = (2**level - 1) / 2.0 * um_per_px if centred_levels else 0.0
        datasets.append(
            {
                "path": str(level),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, spacing, spacing]},
                    {"type": "translation", "translation": [0.0, shift, shift]},
                ],
            }
        )
    return [
        {
            "version": OME_ZARR_VERSION,
            "name": name,
            "axes": [
                {"name": "c", "type": "channel"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "datasets": datasets,
            "type": "mean" if centred_levels else "nearest",
            "metadata": {"written_by": f"LangSlice {langslice.__version__}"},
        }
    ]


def _window(channel: np.ndarray) -> dict[str, float]:
    """The display range of one channel: its sample type's whole range for 8-bit samples,
    else between :attr:`NapariGrid.window_percentiles` of its samples."""
    if channel.dtype == np.uint8:
        return {"min": 0.0, "max": 255.0, "start": 0.0, "end": 255.0}
    low, high = np.percentile(channel, GRID.window_percentiles)
    info = np.iinfo(channel.dtype) if np.issubdtype(channel.dtype, np.integer) else None
    whole = (float(info.min), float(info.max)) if info else (float(low), float(high))
    return {
        "min": whole[0],
        "max": whole[1],
        "start": float(low),
        "end": float(high if high > low else low + 1),
    }


def _omero(image: SectionImage) -> dict[str, Any]:
    channels = []
    for index, (name, channel) in enumerate(zip(image.names, image.channels, strict=True)):
        colour = CHANNEL_COLOURS.get(name)
        if colour is None:
            colour = "FFFFFF" if len(image.names) == 1 else OTHER_COLOURS[index % 7]
        channels.append(
            {"label": name, "color": colour, "active": True, "window": _window(channel)}
        )
    return {"channels": channels, "rdefs": {"model": "color"}}


def _write_json(path: Path, value: Any) -> None:
    """*value* as the JSON file *path*, its folders made, the way a Zarr store spells it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, indent=2).encode("utf-8"))


def _write_group(folder: Path, attributes: dict[str, Any]) -> None:
    """A Zarr v2 group at *folder* holding *attributes*."""
    _write_json(folder / ".zgroup", {"zarr_format": 2})
    _write_json(folder / ".zattrs", attributes)


def _write_levels(group: Path, levels: list[np.ndarray]) -> None:
    """Each of *levels* ``(c, rows, cols)`` as the Zarr v2 array ``group/<index>``: chunks of one
    channel and at most :attr:`NapariGrid.chunk_px` pixels a side, edge chunks padded with zeros,
    Blosc-compressed, a chunk of zeros left out (it reads as the fill value).

    The store is written chunk by chunk here, not through the ``zarr`` package, whose calls take
    turns on one event loop and so run the sections written at once one at a time.
    """
    from numcodecs import Blosc

    for index, level in enumerate(levels):
        folder = group / str(index)
        chunks = (1, min(GRID.chunk_px, level.shape[1]), min(GRID.chunk_px, level.shape[2]))
        shuffle = Blosc.BITSHUFFLE if level.dtype.itemsize == 1 else Blosc.SHUFFLE
        codec = Blosc(cname="zstd", clevel=5, shuffle=shuffle)
        _write_json(
            folder / ".zarray",
            {
                "shape": list(level.shape),
                "chunks": list(chunks),
                "dtype": level.dtype.str,
                "fill_value": level.dtype.type(0).item(),
                "order": "C",
                "filters": None,
                "dimension_separator": "/",
                "compressor": codec.get_config(),
                "zarr_format": 2,
            },
        )
        _write_json(folder / ".zattrs", {})
        for channel in range(level.shape[0]):
            for row in range(0, level.shape[1], chunks[1]):
                for col in range(0, level.shape[2], chunks[2]):
                    block = level[channel, row : row + chunks[1], col : col + chunks[2]]
                    if not block.any():
                        continue
                    chunk = np.zeros(chunks, dtype=level.dtype)
                    chunk[0, : block.shape[0], : block.shape[1]] = block
                    key = folder / str(channel) / str(row // chunks[1]) / str(col // chunks[2])
                    key.parent.mkdir(parents=True, exist_ok=True)
                    key.write_bytes(codec.encode(chunk))


@dataclass(frozen=True)
class RegionValues:
    """A section's label image (``values``) and what each value is: ``ids`` the atlas id and
    ``left`` whether it is the region on the animal's left, value ``i`` at index ``i - 1``."""

    values: np.ndarray
    ids: np.ndarray
    left: np.ndarray


def region_values(regions: np.ndarray, left: np.ndarray) -> RegionValues:
    """Number each (atlas id, hemisphere) of *regions* from 1, in the order of the ids, left
    before right; 0 stays 0.

    Each pixel is its id's place among the ids present, twice that or one more for the right
    hemisphere; the numbers are counted over those few places, not sorted over the pixels.
    """
    ids = np.unique(regions)
    places = np.searchsorted(ids, regions)
    places *= 2
    places += ~left
    present = np.bincount(places.ravel(), minlength=2 * len(ids)) > 0
    if ids[0] == 0:
        present[:2] = False
    kept = np.flatnonzero(present)
    numbers = np.cumsum(present)
    numbers[~present] = 0
    dtype = np.uint16 if len(kept) <= np.iinfo(np.uint16).max else np.uint32
    return RegionValues(
        numbers.astype(dtype)[places], ids[kept // 2].astype(np.int64), kept % 2 == 0
    )


def _image_label(placed: Placed, numbered: RegionValues) -> dict[str, Any]:
    """The ``image-label`` metadata of a section's label image: each value's colour and
    properties."""
    ontology = ontology_of(placed.workspace.atlas)
    colors: list[dict[str, Any]] = []
    properties: list[dict[str, Any]] = []
    for value, (region, on_left) in enumerate(
        zip(numbered.ids.tolist(), numbered.left.tolist(), strict=True), start=1
    ):
        colour = ontology.colour.get(int(region), (128, 128, 128))
        colors.append({"label-value": value, "rgba": [*colour, 255]})
        properties.append(
            {
                "label-value": value,
                "index": value,
                "id": int(region),
                "acronym": ontology.acronym.get(int(region), str(region)),
                "name": ontology.name.get(int(region), ""),
                "hemisphere": SIDES[0] if on_left else SIDES[1],
            }
        )
    return {
        "version": OME_ZARR_VERSION,
        "colors": colors,
        "properties": properties,
        "source": {"image": "../../"},
    }


def write_section(placed: Placed, record: SectionRecord, path: Path) -> SectionImage:
    """Write one section's OME-Zarr at *path* (replacing it); its image as written.

    ``ValueError`` when its applied record or image file cannot be read.
    """
    frame = section_frame(placed.state, placed.workspace, record)
    warp, _stored = placed.warp(record)
    image = section_image(placed, record, frame.file_size)
    size = (image.channels.shape[2], image.channels.shape[1])
    maps = section_maps(placed.workspace, frame, warp, size=size)
    numbered = region_values(maps.labels, left_of(placed.workspace, maps))
    if path.exists():
        remove_tree(path)
    image_levels = _levels(image.channels, _halved_image)
    _write_group(
        path,
        {
            "multiscales": _multiscales(
                record.id, len(image_levels), maps.um_per_px, centred_levels=True
            ),
            "omero": _omero(image),
        },
    )
    _write_levels(path, image_levels)
    _write_group(path / "labels", {"labels": [REGIONS_LABEL]})
    levels = _levels(numbered.values[None], lambda above: above[:, ::2, ::2])
    regions = path / "labels" / REGIONS_LABEL
    _write_group(
        regions,
        {
            "multiscales": _multiscales(
                REGIONS_LABEL, len(levels), maps.um_per_px, centred_levels=False
            ),
            "image-label": _image_label(placed, numbered),
        },
    )
    _write_levels(regions, levels)
    return image


def _load_atlas(placed: Placed) -> None:
    """Load the atlas and its ontology here, once, before the sections written at once ask for
    them (each would load its own)."""
    ontology_of(placed.workspace.atlas)


def _section_bytes(placed: Placed, record: SectionRecord) -> int:
    """The memory writing *record*'s section holds at most (:class:`NapariWork`); 0 when its file
    does not say its size (writing it then fails with its own reason)."""
    try:
        file_size = header_size(placed.workspace.image_path(record.id))
    except IMAGE_FAILURES:
        return 0
    (width, height), _factor = grid_size(file_size)
    return max(
        width * height * WORK.bytes_per_grid_px,
        file_size[0] * file_size[1] * WORK.bytes_per_file_px,
    )


def _section_cost(placed: Placed, records: list[SectionRecord]) -> executor.Cost:
    """The cores each section holds while it is written: all of them in turn for the sections that
    fill the memory :class:`NapariWork` allows, so as many sections run at once as fit in it."""
    biggest = max(_section_bytes(placed, record) for record in records)
    total_gib = machine_memory_gib()
    if not biggest or total_gib is None:
        return executor.ONE_CORE
    allowed = total_gib * GIB * WORK.memory_fraction / sharers()
    at_once = max(1, int(allowed // biggest))
    return executor.Cost(cpu=max(1, math.ceil(cpu_cores() / at_once)))


class _Counted:
    """Tells *progress* ``(done, total)`` as sections finish on any thread, one count at a time."""

    def __init__(self, progress: Progress, total: int) -> None:
        self._progress = progress
        self._total = total
        self._done = 0
        self._lock = threading.Lock()

    def one_more(self) -> None:
        """Count one finished section and tell *progress*."""
        with self._lock:
            self._done += 1
            self._progress(self._done, self._total)


def _written(
    placed: Placed, paths: dict[str, Path], counted: _Counted, record: SectionRecord
) -> SectionImage | OSError | ValueError:
    """:func:`write_section` of *record*, or the error it could not be written with."""
    try:
        return write_section(placed, record, paths[record.id])
    except (OSError, ValueError) as exc:
        return exc
    finally:
        counted.one_more()


@dataclass(frozen=True)
class Napari:
    """Each placed section's image with its atlas label images as OME-Zarr (see the module
    text).

    Attributes
    ----------
    sections
        The ids of the sections written (every placed section when empty).
    """

    name: str = "napari"
    label: str = "napari OME-Zarr (.ome.zarr)"
    about: str = (
        "Opens in napari with the napari-ome-zarr plugin: each section's image with its "
        "atlas regions as a label layer."
    )
    group: ExportGroup | None = ExportGroup.ANALYSE
    slow: str = ""
    sections: tuple[str, ...] = ()

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the OME-Zarr images (``PRECONDITION`` when no section is placed)."""
        started = time.perf_counter()
        folder = out / NAPARI_FOLDER
        chosen = set(self.sections)
        skipped: list[dict[str, str]] = []
        records: list[SectionRecord] = []
        for record in placed.state.in_order():
            if chosen and record.id not in chosen:
                continue
            problem = placement_problem(placed.state, record)
            if problem is not None:
                skipped.append({"id": record.id, "reason": problem})
                continue
            records.append(record)
        if not records:
            raise nothing_placed(skipped)
        layout = placed.job.layout
        paths = {
            record.id: folder / f"{layout.section_name(record.id)}{STORE_SUFFIX}"
            for record in records
        }
        if not placed.persist:
            return Written(
                path=str(folder),
                files=[(str(path), "napari_ome_zarr") for path in paths.values()],
                sections=list(paths),
                skipped=skipped,
                written=False,
            )
        files: list[tuple[str, str]] = []
        written: list[str] = []
        downsample: dict[str, int] = {}
        placed.progress(0, len(records))
        _load_atlas(placed)
        images = executor.map(
            partial(_written, placed, paths, _Counted(placed.progress, len(records))),
            records,
            cost=_section_cost(placed, records),
        )
        for record, image in zip(records, images, strict=True):
            if isinstance(image, (OSError, ValueError)):
                skipped.append({"id": record.id, "reason": str(image)})
                continue
            files.append((str(paths[record.id]), "napari_ome_zarr"))
            written.append(record.id)
            if image.downsample > 1:
                downsample[record.id] = image.downsample
        message = f"{len(written)} sections"
        if downsample:
            message += (
                f", {len(downsample)} at a lower resolution "
                f"(at most {GRID.max_long_edge_px} pixels on the long side)"
            )
        return Written(
            path=str(folder),
            message=message,
            files=files,
            sections=written,
            skipped=skipped,
            seconds=time.perf_counter() - started,
            facts={"downsample": downsample},
        )
