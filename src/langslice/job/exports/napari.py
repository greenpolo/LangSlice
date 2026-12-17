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

napari opens it with the napari-ome-zarr plugin: drag the ``.ome.zarr`` folder onto the
window. The label layer opens hidden; show it in the layer list.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

import langslice
from langslice.core.atlas.ontology import ontology_of
from langslice.core.maps.section_maps import placement_problem, section_frame, section_maps
from langslice.core.sections.native import read_region
from langslice.job.exports.exporter import ExportGroup, Placed, Written, nothing_placed
from langslice.job.exports.region_outlines import SIDES, left_of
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


def _write_levels(group: Any, levels: list[np.ndarray]) -> None:
    from numcodecs import Blosc

    for index, level in enumerate(levels):
        chunks = (1, min(GRID.chunk_px, level.shape[1]), min(GRID.chunk_px, level.shape[2]))
        shuffle = Blosc.BITSHUFFLE if level.dtype.itemsize == 1 else Blosc.SHUFFLE
        group.create_array(
            str(index),
            data=np.ascontiguousarray(level),
            chunks=chunks,
            compressors=Blosc(cname="zstd", clevel=5, shuffle=shuffle),
            chunk_key_encoding={"name": "v2", "separator": "/"},
        )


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
    import zarr

    frame = section_frame(placed.state, placed.workspace, record)
    warp, _stored = placed.warp(record)
    image = section_image(placed, record, frame.file_size)
    size = (image.channels.shape[2], image.channels.shape[1])
    maps = section_maps(placed.workspace, frame, warp, size=size)
    numbered = region_values(maps.labels, left_of(placed.workspace, maps))
    if path.exists():
        remove_tree(path)
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    image_levels = _levels(image.channels, _halved_image)
    root.attrs.put(
        {
            "multiscales": _multiscales(
                record.id, len(image_levels), maps.um_per_px, centred_levels=True
            ),
            "omero": _omero(image),
        }
    )
    _write_levels(root, image_levels)
    labels = root.create_group("labels")
    labels.attrs.put({"labels": [REGIONS_LABEL]})
    levels = _levels(numbered.values[None], lambda above: above[:, ::2, ::2])
    group = labels.create_group(REGIONS_LABEL)
    group.attrs.put(
        {
            "multiscales": _multiscales(
                REGIONS_LABEL, len(levels), maps.um_per_px, centred_levels=False
            ),
            "image-label": _image_label(placed, numbered),
        }
    )
    _write_levels(group, levels)
    return image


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
        for done, record in enumerate(records, 1):
            try:
                image = write_section(placed, record, paths[record.id])
            except (OSError, ValueError) as exc:
                skipped.append({"id": record.id, "reason": str(exc)})
                placed.progress(done, len(records))
                continue
            files.append((str(paths[record.id]), "napari_ome_zarr"))
            written.append(record.id)
            if image.downsample > 1:
                downsample[record.id] = image.downsample
            placed.progress(done, len(records))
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
