"""A job's sections with their atlas label images as OME-Zarr 0.4 stores napari opens,
``exports/napari/<name>.ome.zarr`` (``docs/reference/file_formats.md``): the image file as
stored, at most :attr:`NapariGrid.max_long_edge_px` long, and ``labels/regions`` numbering
each region of each hemisphere from 1 (napari colours the Allen atlas's large ids only with
numba)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

import langslice
from langslice.core.atlas.detail import SIDE_NAMES
from langslice.core.atlas.ontology import ontology_of
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.maps.section_maps import section_frame
from langslice.core.sections.native import read_region
from langslice.core.sections.reading import file_size as header_size
from langslice.job.exports.maps import section_labels
from langslice.job.exports.placed import (
    NapariFacts,
    Placed,
    Written,
    each_section,
    placed_records,
    sections_cost,
    split,
)
from langslice.runtime.files import remove_tree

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
    """A section's grid: at most ``max_long_edge_px`` long (the file halved until it is),
    levels down to ``min_level_edge_px``, chunks of ``chunk_px``, and the display range of
    samples wider than 8 bits between their ``window_percentiles``."""

    max_long_edge_px: int = 8192
    min_level_edge_px: int = 512
    chunk_px: int = 1024
    window_percentiles: tuple[float, float] = (0.5, 99.5)


GRID = NapariGrid()


@dataclass(frozen=True)
class NapariWork:
    """A section's memory while it is written: ``bytes_per_grid_px`` a grid pixel or
    ``bytes_per_file_px`` a file pixel (decoded whole), whichever is more."""

    bytes_per_grid_px: int = 100
    bytes_per_file_px: int = 8


WORK = NapariWork()


@dataclass(frozen=True)
class SectionImage:
    """A section's image on its grid: ``channels`` ``(c, rows, cols)`` in the file's sample
    type, their ``names`` and ``downsample`` file pixels per grid pixel."""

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
    """The file's channels as planes: a colour page's red, green and blue (one for ``gray``),
    or each page."""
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
    """Each channel's 2x2 means (an odd last row or column left out) in its sample type,
    integers rounded half to even."""
    rows, cols = channels.shape[1] // 2, channels.shape[2] // 2
    cut = channels[:, : 2 * rows, : 2 * cols]
    means = cut.reshape(len(channels), rows, 2, cols, 2).mean(axis=(2, 4), dtype=np.float64)
    if np.issubdtype(channels.dtype, np.integer):
        means = np.rint(means)
    return means.astype(channels.dtype)


def _levels(base: np.ndarray, halve: Callable[[np.ndarray], np.ndarray]) -> list[np.ndarray]:
    """*base* and each level half the one above, down to ``min_level_edge_px``."""
    levels = [base]
    while max(levels[-1].shape[1:]) > GRID.min_level_edge_px and min(levels[-1].shape[1:]) > 1:
        levels.append(halve(levels[-1]))
    return levels


def _multiscales(
    name: str, count: int, um_per_px: float, *, centred_levels: bool
) -> list[dict[str, Any]]:
    """The ``multiscales`` of *count* levels on ``(c, y, x)``; *centred_levels* for levels of
    means (else of every second pixel)."""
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
    """One channel's display range: 0 to 255 for 8-bit samples, else between the
    ``window_percentiles``."""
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
    """*value* as the JSON file *path*, its folders made."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, indent=2).encode("utf-8"))


def _write_group(folder: Path, attributes: dict[str, Any]) -> None:
    """A Zarr v2 group at *folder* holding *attributes*."""
    _write_json(folder / ".zgroup", {"zarr_format": 2})
    _write_json(folder / ".zattrs", attributes)


def _write_levels(group: Path, levels: list[np.ndarray]) -> None:
    """Each of *levels* as the Zarr v2 array ``group/<index>``, Blosc chunks of one channel, a
    chunk of zeros left out; written here, as ``zarr``'s one event loop would run the sections
    written at once one at a time."""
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
    """A section's label image and each value's atlas id and hemisphere (value ``i`` at
    ``i - 1``)."""

    values: np.ndarray
    ids: np.ndarray
    left: np.ndarray


def region_values(regions: np.ndarray, left: np.ndarray) -> RegionValues:
    """Number each (atlas id, hemisphere) of *regions* from 1 in the ids' order, left before
    right; 0 stays 0."""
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
    """The ``image-label`` metadata: each value's colour and properties."""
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
                "hemisphere": SIDE_NAMES["left" if on_left else "right"],
            }
        )
    return {
        "version": OME_ZARR_VERSION,
        "colors": colors,
        "properties": properties,
        "source": {"image": "../../"},
    }


def write_section(placed: Placed, record: SectionRecord, path: Path) -> SectionImage:
    """Write one section's store at *path*, replacing it; ``ValueError`` when it cannot be
    read."""
    frame = section_frame(placed.state, placed.workspace, record)
    warp = placed.warp(record)
    image = section_image(placed, record, frame.file_size)
    size = (image.channels.shape[2], image.channels.shape[1])
    labelled = section_labels(placed.workspace, frame, warp, size=size)
    numbered = region_values(labelled.labels, labelled.left)
    if path.exists():
        remove_tree(path)
    image_levels = _levels(image.channels, _halved_image)
    _write_group(
        path,
        {
            "multiscales": _multiscales(
                record.id, len(image_levels), labelled.um_per_px, centred_levels=True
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
                REGIONS_LABEL, len(levels), labelled.um_per_px, centred_levels=False
            ),
            "image-label": _image_label(placed, numbered),
        },
    )
    _write_levels(regions, levels)
    return image


def _section_bytes(stack: Placed, record: SectionRecord) -> int:
    """The memory writing the section holds (:class:`NapariWork`); 0 for an unreadable file."""
    try:
        file_size = header_size(stack.workspace.image_path(record.id))
    except IMAGE_FAILURES:
        return 0
    (width, height), _factor = grid_size(file_size)
    return max(
        width * height * WORK.bytes_per_grid_px,
        file_size[0] * file_size[1] * WORK.bytes_per_file_px,
    )


def write_napari(stack: Placed, sections: Sequence[str]) -> Written:
    """Write the stores of the placed sections among *sections* (every one when empty), as
    many at once as fit in memory; refused when none is placed."""
    records, skipped = placed_records(stack, sections)
    folder = stack.out / NAPARI_FOLDER
    layout = stack.job.layout
    ontology_of(stack.workspace.atlas)

    def write(record: SectionRecord) -> tuple[Path, int]:
        path = folder / f"{layout.section_name(record.id)}{STORE_SUFFIX}"
        return path, write_section(stack, record, path).downsample

    cost = sections_cost(max(_section_bytes(stack, record) for record in records))
    done, failed = split(records, each_section(stack, records, write, cost))
    downsample = {record.id: factor for record, (_path, factor) in done if factor > 1}
    message = f"{len(done)} sections"
    if downsample:
        message += (
            f", {len(downsample)} at a lower resolution "
            f"(at most {GRID.max_long_edge_px} pixels on the long side)"
        )
    return Written(
        path=folder,
        message=message,
        files=[path for _record, (path, _factor) in done],
        sections=[record.id for record, _outcome in done],
        skipped=[*skipped, *failed],
        facts=NapariFacts(downsample=downsample),
    )
