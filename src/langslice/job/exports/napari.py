"""A job's sections with their atlas label images as OME-Zarr 0.4 stores napari opens,
``exports/napari/<name>.ome.zarr`` (``docs/reference/file_formats.md``): the image file as
stored, at most :attr:`NapariGrid.max_long_edge_px` long, and ``labels/regions`` numbering
each region of each hemisphere from 1 (napari colours the Allen atlas's large ids only with
numba)."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

import langslice
from langslice.core.atlas.detail import SIDE_NAMES
from langslice.core.atlas.ontology import ontology_of
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.jsonable import Json, JsonObject
from langslice.core.maps.section_maps import section_frame
from langslice.core.sections.native import section_region
from langslice.job.exports.maps import section_labels
from langslice.job.exports.placed import (
    NapariFacts,
    Placed,
    Written,
    each_section,
    placed_records,
    sections_cost,
)
from langslice.runtime.files import remove_tree

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord

OME_ZARR_VERSION = "0.4"
REGIONS_LABEL = "regions"
CHANNEL_COLOURS = {"red": "FF0000", "green": "00FF00", "blue": "0000FF", "gray": "FFFFFF"}
OTHER_COLOURS = ("00FFFF", "FF00FF", "FFFF00", "FFFFFF", "FF0000", "00FF00", "0000FF")
RESIZABLE = (np.uint8, np.uint16, np.int16, np.float32, np.float64)
BLOSC: JsonObject = {"id": "blosc", "cname": "zstd", "clevel": 5}
BYTE_SHUFFLE, BIT_SHUFFLE = 1, 2


@dataclass(frozen=True)
class NapariGrid:
    """A section's grid: at most ``max_long_edge_px`` long (the file halved until it is),
    levels down to ``min_level_edge_px``, chunks of ``chunk_px``, the display range of samples
    wider than 8 bits between their ``window_percentiles``, and its memory while written:
    ``bytes_per_grid_px`` a grid pixel or ``bytes_per_file_px`` a file pixel, the more."""

    max_long_edge_px: int = 8192
    min_level_edge_px: int = 512
    chunk_px: int = 1024
    window_percentiles: tuple[float, float] = (0.5, 99.5)
    bytes_per_grid_px: int = 100
    bytes_per_file_px: int = 8


GRID = NapariGrid()


def grid_size(file_size: tuple[int, int]) -> tuple[tuple[int, int], int]:
    """The export grid's ``(width, height)`` for a file of *file_size*, and its downsample."""
    factor = 1
    while max(file_size) / factor > GRID.max_long_edge_px:
        factor *= 2
    width, height = (math.ceil(edge / factor) for edge in file_size)
    return (width, height), factor


def section_image(
    placed: Placed, record: SectionRecord, file_size: tuple[int, int]
) -> tuple[np.ndarray, tuple[str, ...], int]:
    """The section's image file on its export grid: channels ``(c, rows, cols)`` in the file's
    sample type (a colour page's red, green and blue, or each page), their names and the file
    pixels per grid pixel."""
    size, factor = grid_size(file_size)
    pages = section_region(placed.workspace, record.id, (0, 0, *file_size), factor).pages
    known = tuple(placed.workspace.channel_names(record.id))
    if len(pages) == 1 and pages[0].ndim == 3:
        count = 1 if known == ("gray",) else min(3, pages[0].shape[-1])
        planes = [pages[0][..., index] for index in range(count)]
    else:
        planes = [page if page.ndim == 2 else page[..., :3].mean(axis=-1) for page in pages]
    resized: list[np.ndarray] = []
    for page in planes:
        plane = page
        if page.dtype == np.bool_:
            plane = page.astype(np.uint8) * 255
        elif page.dtype.type not in RESIZABLE:
            plane = page.astype(np.float32)
        same = (plane.shape[1], plane.shape[0]) == size
        held = plane if same else cv2.resize(plane, size, interpolation=cv2.INTER_AREA)
        resized.append(np.ascontiguousarray(held))
    names = (
        known if len(known) == len(resized) else tuple(f"ch{i + 1}" for i in range(len(resized)))
    )
    return np.stack(resized), names, factor


def _halved_image(channels: np.ndarray) -> np.ndarray:
    """Each channel's 2x2 means (an odd last row or column left out) in its sample type,
    integers rounded half to even."""
    rows, cols = channels.shape[1] // 2, channels.shape[2] // 2
    cut = channels[:, : 2 * rows, : 2 * cols]
    means = cut.reshape(len(channels), rows, 2, cols, 2).mean(axis=(2, 4), dtype=np.float64)
    if np.issubdtype(channels.dtype, np.integer):
        means = np.rint(means)
    return means.astype(channels.dtype)


def _levels(base: np.ndarray, *, means: bool) -> list[np.ndarray]:
    """*base* and each level half the one above, down to ``min_level_edge_px``: its 2x2
    *means*, else every second pixel."""
    levels = [base]
    while max(levels[-1].shape[1:]) > GRID.min_level_edge_px and min(levels[-1].shape[1:]) > 1:
        above = levels[-1]
        levels.append(_halved_image(above) if means else above[:, ::2, ::2])
    return levels


def _multiscales(name: str, count: int, um_per_px: float, *, means: bool) -> list[JsonObject]:
    """The ``multiscales`` of *count* levels on ``(c, y, x)``: levels of 2x2 *means* (centred),
    else of every second pixel."""
    datasets: list[JsonObject] = []
    for level in range(count):
        spacing = um_per_px * 2**level
        shift = (2**level - 1) / 2.0 * um_per_px if means else 0.0
        transforms: list[JsonObject] = [
            {"type": "scale", "scale": [1.0, spacing, spacing]},
            {"type": "translation", "translation": [0.0, shift, shift]},
        ]
        datasets.append({"path": str(level), "coordinateTransformations": transforms})
    axes: list[JsonObject] = [
        {"name": "c", "type": "channel"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]
    return [
        {
            "version": OME_ZARR_VERSION,
            "name": name,
            "axes": axes,
            "datasets": datasets,
            "type": "mean" if means else "nearest",
            "metadata": {"written_by": f"LangSlice {langslice.__version__}"},
        }
    ]


def _window(channel: np.ndarray) -> dict[str, float]:
    """One channel's display range: 0 to 255 for 8-bit samples, else between the
    ``window_percentiles``."""
    if channel.dtype == np.uint8:
        return {"min": 0.0, "max": 255.0, "start": 0.0, "end": 255.0}
    low, high = (float(v) for v in np.percentile(channel, GRID.window_percentiles))
    whole = (low, high)
    if np.issubdtype(channel.dtype, np.integer):
        info = np.iinfo(channel.dtype)
        whole = (float(info.min), float(info.max))
    return {"min": whole[0], "max": whole[1], "start": low, "end": high if high > low else low + 1}


def _write_json(path: Path, value: Json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, indent=2).encode("utf-8"))


def _encoded(codec: JsonObject, chunk: np.ndarray) -> bytes:
    """*chunk* compressed by numcodecs' Blosc codec *codec* (numcodecs has no types)."""
    numcodecs = importlib.import_module("numcodecs")
    encoded = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=codec["shuffle"]).encode(chunk)
    if not isinstance(encoded, bytes):
        raise TypeError("numcodecs' Blosc codec returned no bytes")
    return encoded


def _write_group(folder: Path, attributes: JsonObject, levels: list[np.ndarray]) -> None:
    """A Zarr v2 group at *folder* holding *attributes* and each of *levels* as the array
    ``<index>``, Blosc chunks of one channel, a chunk of zeros left out; written here, as
    ``zarr``'s one event loop would run the sections written at once one at a time."""
    _write_json(folder / ".zgroup", {"zarr_format": 2})
    _write_json(folder / ".zattrs", attributes)
    for index, level in enumerate(levels):
        array = folder / str(index)
        chunks = (1, min(GRID.chunk_px, level.shape[1]), min(GRID.chunk_px, level.shape[2]))
        shuffle = BIT_SHUFFLE if level.dtype.itemsize == 1 else BYTE_SHUFFLE
        codec: JsonObject = {**BLOSC, "shuffle": shuffle, "blocksize": 0}
        _write_json(
            array / ".zarray",
            {
                "shape": list(level.shape),
                "chunks": list(chunks),
                "dtype": level.dtype.str,
                "fill_value": 0.0 if level.dtype.kind == "f" else 0,
                "order": "C",
                "filters": None,
                "dimension_separator": "/",
                "compressor": codec,
                "zarr_format": 2,
            },
        )
        _write_json(array / ".zattrs", {})
        for channel in range(level.shape[0]):
            for row in range(0, level.shape[1], chunks[1]):
                for col in range(0, level.shape[2], chunks[2]):
                    block = level[channel, row : row + chunks[1], col : col + chunks[2]]
                    if not block.any():
                        continue
                    chunk = np.zeros(chunks, dtype=level.dtype)
                    chunk[0, : block.shape[0], : block.shape[1]] = block
                    key = array / str(channel) / str(row // chunks[1]) / str(col // chunks[2])
                    key.parent.mkdir(parents=True, exist_ok=True)
                    key.write_bytes(_encoded(codec, chunk))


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


def write_section(placed: Placed, record: SectionRecord, path: Path) -> int:
    """Write one section's store at *path*, replacing it; its downsample. ``ValueError`` when it
    cannot be read."""
    frame = section_frame(placed.state, placed.workspace, record)
    warp = placed.warp(record)
    channels, names, factor = section_image(placed, record, frame.file_size)
    size = (channels.shape[2], channels.shape[1])
    labelled = section_labels(placed.workspace, frame, warp, size=size)
    numbered = region_values(labelled.labels, labelled.left)
    if path.exists():
        remove_tree(path)
    omero: list[JsonObject] = []
    for index, (name, channel) in enumerate(zip(names, channels, strict=True)):
        colour = CHANNEL_COLOURS.get(name) or (
            "FFFFFF" if len(names) == 1 else OTHER_COLOURS[index % 7]
        )
        omero.append({"label": name, "color": colour, "active": True, "window": _window(channel)})
    image_levels = _levels(channels, means=True)
    um_per_px = labelled.um_per_px
    attributes = {
        "multiscales": _multiscales(record.id, len(image_levels), um_per_px, means=True),
        "omero": {"channels": omero, "rdefs": {"model": "color"}},
    }
    _write_group(path, attributes, image_levels)
    _write_group(path / "labels", {"labels": [REGIONS_LABEL]}, [])
    ontology = ontology_of(placed.workspace.atlas)
    colors: list[JsonObject] = []
    properties: list[JsonObject] = []
    pairs = zip(numbered.ids.tolist(), numbered.left.tolist(), strict=True)
    for value, (region, on_left) in enumerate(pairs, start=1):
        colors.append(
            {"label-value": value, "rgba": [*ontology.colour.get(region, (128,) * 3), 255]}
        )
        properties.append(
            {
                "label-value": value,
                "index": value,
                "id": int(region),
                "acronym": ontology.acronym.get(region, str(region)),
                "name": ontology.name.get(region, ""),
                "hemisphere": SIDE_NAMES["left" if on_left else "right"],
            }
        )
    levels = _levels(numbered.values[None], means=False)
    label = {"version": OME_ZARR_VERSION, "colors": colors, "properties": properties}
    regions = {
        "multiscales": _multiscales(REGIONS_LABEL, len(levels), um_per_px, means=False),
        "image-label": {**label, "source": {"image": "../../"}},
    }
    _write_group(path / "labels" / REGIONS_LABEL, regions, levels)
    return factor


def _section_bytes(stack: Placed, record: SectionRecord) -> int:
    """The memory writing the section holds (:class:`NapariGrid`); 0 for an unreadable file."""
    try:
        file_size = stack.workspace.file_size(record.id)
    except IMAGE_FAILURES:
        return 0
    (width, height), _factor = grid_size(file_size)
    grid_bytes = width * height * GRID.bytes_per_grid_px
    return max(grid_bytes, file_size[0] * file_size[1] * GRID.bytes_per_file_px)


def write_napari(stack: Placed, sections: Sequence[str]) -> Written:
    """Write the stores of the placed sections among *sections* (every one when empty), as
    many at once as fit in memory; refused when none is placed."""
    records, skipped = placed_records(stack, sections)
    folder = stack.out / "napari"
    ontology_of(stack.workspace.atlas)

    def write(record: SectionRecord) -> tuple[Path, int]:
        path = folder / f"{stack.job.layout.section_name(record.id)}.ome.zarr"
        return path, write_section(stack, record, path)

    cost = sections_cost(max(_section_bytes(stack, record) for record in records))
    done, failed = each_section(stack, records, write, cost)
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
