"""Slide files: each scene of a CZI, ND2, LIF, VSI, SVS, NDPI, OME-TIFF or OME-Zarr as a section.

A slide holds several sections (scenes, or series) in one file of a format LangSlice does not
read directly. :func:`slide_scenes` lists a slide's sections and :func:`write_scene` writes one
as a pyramidal OME-TIFF with its pixel size and channel names, levels halved down to
:attr:`Pyramid.smallest_edge_px`: from full resolution, or from the working level only (a
working copy, for a format whose reader reads windows fast: :attr:`SlideFormat.windows`). A
working copy's full-resolution pixels are read from the slide (:func:`held_slide`).

The readers: bioio's plugins for CZI (``bioio-czi``), ND2 (``bioio-nd2``), LIF
(``bioio-lif``), OME-TIFF (``bioio-ome-tiff``) and OME-Zarr (``bioio-ome-zarr``);
``tiffslide`` for Aperio SVS and Hamamatsu NDPI; Bio-Formats (``bioio-bioformats``, on a Java
runtime fetched on first use) for Olympus VSI.

Bio-Formats' Java libraries are downloaded into a folder of scyjava's cache (``~/.jgo``) the
first time a VSI is opened, and that folder is reused whenever it holds any library, finished
or not; the lock file is written last. A folder without one (a first download cut short) is
removed before Java starts, under a file lock, so the download runs again whole.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np

from langslice.core.refusal import RefusedError
from langslice.core.sections.reading import WORKING_MIN_EDGE
from langslice.runtime.files import scratch_folder

Reader = Literal[
    "bioio-czi",
    "bioio-nd2",
    "bioio-lif",
    "bioio-ome-tiff",
    "bioio-ome-zarr",
    "tiffslide",
    "bioio-bioformats",
]
BioioReader = Literal[
    "bioio-czi", "bioio-nd2", "bioio-lif", "bioio-ome-tiff", "bioio-ome-zarr", "bioio-bioformats"
]


@dataclass(frozen=True)
class SlideFormat:
    """One slide format: the file name endings that mark it, the reader that opens it, and
    whether that reader reads a full-resolution window about as fast as a converted OME-TIFF
    (*windows*: a working copy is kept, else a full copy)."""

    name: str
    suffixes: tuple[str, ...]
    reader: Reader
    windows: bool


SLIDE_FORMATS: tuple[SlideFormat, ...] = (
    SlideFormat("Zeiss CZI", (".czi",), "bioio-czi", True),
    SlideFormat("Nikon ND2", (".nd2",), "bioio-nd2", False),
    SlideFormat("Leica LIF", (".lif",), "bioio-lif", True),
    SlideFormat("OME-TIFF", (".ome.tif", ".ome.tiff", ".ome.btf"), "bioio-ome-tiff", False),
    SlideFormat("OME-Zarr", (".ome.zarr", ".zarr"), "bioio-ome-zarr", True),
    SlideFormat("Aperio SVS", (".svs",), "tiffslide", True),
    SlideFormat("Hamamatsu NDPI", (".ndpi",), "tiffslide", True),
    SlideFormat("Olympus VSI", (".vsi",), "bioio-bioformats", False),
)
SLIDE_SUFFIXES: tuple[str, ...] = tuple(s for f in SLIDE_FORMATS for s in f.suffixes)
CONVERTED_SUFFIX = ".ome.tif"
EXTRA_SCENE = re.compile(r"(?i)\b(label|macro|overview|thumbnail|preview|slide ?preview)\b")


@dataclass(frozen=True)
class Pyramid:
    """How a scene is written: square tiles, halved levels down to a small edge, codecs.

    ``strip_rows`` rows of the full-resolution scene are read at a time (a multiple of
    ``tile_px``, raised to the reader's own block height); colour scans are stored as JPEG at
    ``jpeg_quality``, every other scan losslessly with ``zlib`` after horizontal differencing.
    """

    tile_px: int = 512
    smallest_edge_px: int = 1024
    strip_rows: int = 2048
    max_strip_bytes: int = 768 * 1024 * 1024
    jpeg_quality: int = 90


PYRAMID = Pyramid()


def slide_format(path: str | Path) -> SlideFormat | None:
    """The slide format *path* is in, by its name; None for anything else."""
    name = Path(path).name.lower()
    for found in SLIDE_FORMATS:
        if name.endswith(found.suffixes):
            return found
    return None


def slide_stem(path: str | Path) -> str:
    """*path*'s file name without its slide suffix (``a.ome.tif`` -> ``a``), else its stem."""
    name = Path(path).name
    found = slide_format(name)
    if found is not None:
        lowered = name.lower()
        for suffix in found.suffixes:
            if lowered.endswith(suffix):
                return name[: -len(suffix)]
    return Path(name).stem


def is_slide(path: str | Path) -> bool:
    """Whether *path* is a slide to convert: a slide format, except an OME-TIFF LangSlice
    reads as it is (one image of plain YX, YXS or CYX planes, 8 or 16 bits)."""
    found = slide_format(path)
    if found is None:
        return False
    if found.name == "OME-TIFF":
        return not _reads_as_is(path)
    return True


def _reads_as_is(path: str | Path) -> bool:
    import tifffile

    try:
        with tifffile.TiffFile(path) as handle:
            series = handle.series
            if len(series) != 1:
                return False
            return series[0].axes in ("YX", "YXS", "CYX") and series[0].dtype in (
                np.uint8,
                np.uint16,
            )
    except (OSError, ValueError, tifffile.TiffFileError):
        return False


RGB_SCENE = ("rgb",)


@dataclass(frozen=True)
class Scene:
    """One section of a slide.

    ``index`` is the file's own scene or series number (QuPath's ``--series`` for a
    Bio-Formats file), ``size`` is ``(width, height)`` at full resolution, ``channels`` names
    each plane (:data:`RGB_SCENE` for a colour scene), ``pixel_size_um`` None when the file
    records none.
    """

    index: int
    name: str
    size: tuple[int, int]
    channels: tuple[str, ...]
    dtype: str
    pixel_size_um: float | None

    @property
    def rgb(self) -> bool:
        """Whether the scene is one colour image."""
        return self.channels == RGB_SCENE


Box = tuple[int, int, int, int]


class SlideReader(Protocol):
    """An open slide: its scenes and their full-resolution windows."""

    scenes: list[Scene]

    def block_rows(self, scene: Scene) -> int:
        """The height of the blocks the file stores the scene in (rows read together)."""
        ...

    def window(self, scene: Scene, plane: int, box: Box) -> np.ndarray:
        """The pixels ``(x0, y0, x1, y1)`` of plane *plane* (``(rows, cols)``), or of the RGB
        scene (``(rows, cols, 3)``)."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class BioFormatsCache:
    """Where scyjava keeps the Bio-Formats libraries: ``envs/ome/formats-gpl/<key>`` under
    its cache folder, each finished one holding ``lock_file``; ``guard`` is the file lock
    LangSlice holds while it checks them and Java starts."""

    environments: tuple[str, ...] = ("envs", "ome", "formats-gpl")
    lock_file: str = "jgo.lock.toml"
    guard: str = "langslice-bioformats.lock"


BIOFORMATS_CACHE = BioFormatsCache()


def _open_with_java(open_image: Callable[[], Any]) -> Any:
    """*open_image* run once Bio-Formats' unfinished library folders are gone (see the module
    text); while Java has not started, under the cache's file lock."""
    import scyjava
    import scyjava.config
    from filelock import FileLock

    if scyjava.jvm_started():
        return open_image()
    cache = Path(scyjava.config.get_cache_dir())
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / BIOFORMATS_CACHE.guard)):
        found = cache.joinpath(*BIOFORMATS_CACHE.environments)
        for folder in sorted(found.iterdir()) if found.is_dir() else []:
            if folder.is_dir() and not (folder / BIOFORMATS_CACHE.lock_file).is_file():
                shutil.rmtree(folder, ignore_errors=True)
        return open_image()


def _bioio_reader(kind: BioioReader) -> Any:
    match kind:
        case "bioio-czi":
            from bioio_czi import Reader
        case "bioio-nd2":
            from bioio_nd2 import Reader
        case "bioio-lif":
            from bioio_lif import Reader
        case "bioio-ome-tiff":
            from bioio_ome_tiff import Reader
        case "bioio-ome-zarr":
            from bioio_ome_zarr import Reader
        case "bioio-bioformats":
            from bioio_bioformats import Reader
    return Reader


class BioioSlide:
    """A slide read through bioio: each scene's middle Z plane at the first time point.

    A CZI stores colour as blue, green, red (its Bgr24 and Bgr48 pixel types) and
    ``bioio-czi`` hands the samples over in that order: they are turned to red, green, blue.
    """

    def __init__(self, path: str | Path, kind: BioioReader) -> None:
        from bioio import BioImage
        from bioio_base.exceptions import UnsupportedFileFormatError

        self.bgr = kind == "bioio-czi"
        reader = _bioio_reader(kind)

        def opened() -> Any:
            return BioImage(str(path), reader=reader)

        try:
            self.image = opened() if kind != "bioio-bioformats" else _open_with_java(opened)
        except UnsupportedFileFormatError as exc:
            raise ValueError(f"{Path(path).name} could not be opened with {kind}") from exc
        self.scenes = []
        names = self._ome_names(kind)
        for index, scene_id in enumerate(self.image.scenes):
            self.image.set_scene(index)
            dims = self.image.dims
            rgb = "S" in dims.order and int(dims.S) in (3, 4)
            channels = tuple(str(name) for name in self.image.channel_names or ())
            planes = 1 if rgb else int(dims.C)
            size_x = self.image.physical_pixel_sizes.X
            self.scenes.append(
                Scene(
                    index=index,
                    name=names[index] if index < len(names) and names[index] else str(scene_id),
                    size=(int(dims.X), int(dims.Y)),
                    channels=channels[:planes] if not rgb else RGB_SCENE,
                    dtype=str(self.image.dtype),
                    pixel_size_um=float(size_x) if size_x else None,
                )
            )

    def _ome_names(self, kind: BioioReader) -> list[str]:
        """An OME-TIFF's image names (its scene ids are only ``Image:<n>``)."""
        if kind != "bioio-ome-tiff":
            return []
        return [str(image.name or "") for image in self.image.ome_metadata.images]

    def _data(self, scene: Scene, plane: int) -> Any:
        self.image.set_scene(scene.index)
        dims = self.image.dims
        middle = int(dims.Z) // 2 if "Z" in dims.order else 0
        selected: dict[str, int] = {}
        if "T" in dims.order:
            selected["T"] = 0
        if "Z" in dims.order:
            selected["Z"] = middle
        if "C" in dims.order:
            selected["C"] = 0 if scene.rgb else plane
        order = "YXS" if scene.rgb else "YX"
        return self.image.get_image_dask_data(order, **selected)

    def block_rows(self, scene: Scene) -> int:
        chunks = self._data(scene, 0).chunks
        return int(max(chunks[0])) if chunks and chunks[0] else PYRAMID.tile_px

    def window(self, scene: Scene, plane: int, box: Box) -> np.ndarray:
        x0, y0, x1, y1 = box
        array = np.asarray(self._data(scene, plane)[y0:y1, x0:x1].compute())
        if not scene.rgb:
            return array
        return array[..., 2::-1] if self.bgr else array[..., :3]

    def close(self) -> None:
        """Nothing to close: bioio's readers open the file for each read."""


class TiffSlide:
    """An Aperio SVS or Hamamatsu NDPI scan through tiffslide: one RGB scene, its main image."""

    def __init__(self, path: str | Path) -> None:
        import tiffslide

        self.slide = tiffslide.TiffSlide(str(path))
        width, height = self.slide.dimensions
        mpp = self.slide.properties.get("tiffslide.mpp-x")
        self.scenes = [
            Scene(
                index=0,
                name=Path(path).stem,
                size=(int(width), int(height)),
                channels=RGB_SCENE,
                dtype="uint8",
                pixel_size_um=float(mpp) if mpp else None,
            )
        ]

    def block_rows(self, scene: Scene) -> int:
        return PYRAMID.tile_px

    def window(self, scene: Scene, plane: int, box: Box) -> np.ndarray:
        x0, y0, x1, y1 = box
        region = self.slide.read_region((x0, y0), 0, (x1 - x0, y1 - y0), as_array=True)
        return np.asarray(region)[..., :3]

    def close(self) -> None:
        self.slide.close()


class PlainImage:
    """A PNG, JPEG or TIFF section image as one scene (a QuPath project's plain images), read a
    window at a time where the file allows it."""

    def __init__(self, path: str | Path) -> None:
        from langslice.core.sections.reading import file_size, read_pixel_size_um

        self.path = Path(path)
        width, height = file_size(path)
        pages = self._pages((0, 0, 1, 1))
        rgb = len(pages) == 1 and pages[0].ndim == 3
        names = RGB_SCENE if rgb else tuple(f"ch{index + 1}" for index in range(len(pages)))
        self.scenes = [
            Scene(
                index=0,
                name=self.path.stem,
                size=(width, height),
                channels=names,
                dtype=str(pages[0].dtype),
                pixel_size_um=read_pixel_size_um(path),
            )
        ]

    def _pages(self, box: Box) -> list[np.ndarray]:
        from langslice.core.sections.native import read_region

        return read_region(self.path, box).pages

    def block_rows(self, scene: Scene) -> int:
        return scene.size[1]

    def window(self, scene: Scene, plane: int, box: Box) -> np.ndarray:
        page = np.asarray(self._pages(box)[0 if scene.rgb else plane])
        if scene.rgb:
            return page[..., :3] if page.shape[-1] >= 3 else np.repeat(page[..., :1], 3, -1)
        return page if page.ndim == 2 else page[..., 0]

    def close(self) -> None:
        """Nothing to close: each window opens the file."""


def open_slide(path: str | Path) -> SlideReader:
    """*path* opened by its format's reader: a slide, or a PNG, JPEG or TIFF section image as
    one scene (``ValueError`` for anything else)."""
    found = slide_format(path)
    if found is None:
        from langslice.core.sections.discovery import IMAGE_EXTENSIONS

        if Path(path).suffix.lower() in IMAGE_EXTENSIONS:
            return PlainImage(path)
        raise ValueError(f"{path} is not a slide or section image LangSlice reads")
    if found.reader == "tiffslide":
        return TiffSlide(path)
    return BioioSlide(path, found.reader)


def section_scenes(scenes: list[Scene]) -> list[Scene]:
    """The scenes that are sections: a slide's label, macro, overview and thumbnail
    images are left out (when that leaves none, every scene is kept)."""
    kept = [scene for scene in scenes if not EXTRA_SCENE.search(scene.name)]
    return kept or list(scenes)


def slide_scenes(path: str | Path) -> list[Scene]:
    """The sections of the slide *path*, in the file's order."""
    reader = open_slide(path)
    try:
        return section_scenes(reader.scenes)
    finally:
        reader.close()


def as_stored(rows: np.ndarray) -> np.ndarray:
    """Rows as 8 or 16 bits in the machine's byte order: other integer and float samples
    clipped into 16 bits."""
    if not rows.dtype.isnative:
        rows = rows.astype(rows.dtype.newbyteorder("="))
    if rows.dtype == np.bool_:
        return rows.astype(np.uint8) * 255
    if rows.dtype in (np.uint8, np.uint16):
        return rows
    return np.clip(rows, 0, 65535).astype(np.uint16)


def _halved(array: np.ndarray) -> np.ndarray:
    """*array* (rows, columns[, 3]) at half size, each pixel the mean of the ones it covers."""
    height, width = array.shape[:2]
    size = (max(1, math.ceil(width / 2)), max(1, math.ceil(height / 2)))
    return np.asarray(cv2.resize(array, size, interpolation=cv2.INTER_AREA), dtype=array.dtype)


def level_sizes(size: tuple[int, int], pyramid: Pyramid = PYRAMID) -> list[tuple[int, int]]:
    """``(width, height)`` of each level written for a scene of *size*, full resolution first."""
    sizes = [size]
    while max(sizes[-1]) > pyramid.smallest_edge_px:
        width, height = sizes[-1]
        sizes.append((max(1, math.ceil(width / 2)), max(1, math.ceil(height / 2))))
    return sizes


def _tiles(array: np.ndarray, tile: int) -> Iterator[np.ndarray]:
    for top in range(0, array.shape[0], tile):
        for left in range(0, array.shape[1], tile):
            yield array[top : top + tile, left : left + tile]


def _tiff_options(
    scene: Scene, planes: int, dtype: np.dtype, size_um: float | None, pyramid: Pyramid
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(OME metadata, tifffile write options)`` of a converted scene."""
    metadata: dict[str, Any] = {"axes": "YXS" if scene.rgb else "CYX", "Name": scene.name}
    if size_um:
        metadata.update(
            PhysicalSizeX=size_um,
            PhysicalSizeXUnit="µm",
            PhysicalSizeY=size_um,
            PhysicalSizeYUnit="µm",
        )
    if not scene.rgb:
        names = list(scene.channels) or [f"ch{index + 1}" for index in range(planes)]
        metadata["Channel"] = {"Name": names[:planes]}
    codec: dict[str, Any] = (
        {"compression": "jpeg", "compressionargs": {"level": pyramid.jpeg_quality}}
        if scene.rgb and dtype == np.uint8
        else {"compression": "zlib", "predictor": True}
    )
    tile = (pyramid.tile_px, pyramid.tile_px)
    return metadata, {"tile": tile, "photometric": "rgb" if scene.rgb else "minisblack", **codec}


def working_level(sizes: list[tuple[int, int]], min_edge: int = WORKING_MIN_EDGE) -> int:
    """The smallest level of *sizes* (:func:`level_sizes`) at least *min_edge* long, the level a
    section's working copy is read at (0 when none is)."""
    return max((index for index, size in enumerate(sizes) if max(size) >= min_edge), default=0)


def write_scene(
    reader: SlideReader,
    scene: Scene,
    out: str | Path,
    *,
    first_level: int = 0,
    pixel_size_um: float | None = None,
    progress: Callable[[float], None] | None = None,
    pyramid: Pyramid = PYRAMID,
) -> None:
    """Write *scene* as the pyramidal OME-TIFF *out*, one strip of rows in memory at a time.

    The file holds the levels from *first_level* down (0: full resolution; a working copy
    starts at :func:`working_level`), each pixel as in the full pyramid. *pixel_size_um*
    replaces the size the file records (a QuPath project's own calibration); *progress* hears
    the fraction done. The file appears whole or not at all.
    """
    import tifffile

    out = Path(out)
    width, height = scene.size
    sizes = level_sizes(scene.size, pyramid)
    planes = 1 if scene.rgb else max(1, len(scene.channels))
    sample = 3 if scene.rgb else 1
    first = as_stored(reader.window(scene, 0, (0, 0, width, min(height, 1))))
    dtype = first.dtype
    block = max(pyramid.tile_px, reader.block_rows(scene))
    rows_per_strip = max(block, pyramid.strip_rows)
    row_bytes = width * sample * dtype.itemsize
    rows_per_strip = max(pyramid.tile_px, min(rows_per_strip, pyramid.max_strip_bytes // row_bytes))
    rows_per_strip -= rows_per_strip % pyramid.tile_px
    size_um = pixel_size_um if pixel_size_um is not None else scene.pixel_size_um
    if size_um:
        size_um *= width / float(sizes[first_level][0])
    metadata, options = _tiff_options(scene, planes, dtype, size_um, pyramid)
    out.parent.mkdir(parents=True, exist_ok=True)
    target = out.with_name(f".{out.name}.part")
    try:
        with scratch_folder(".converting-", out.parent) as scratch:
            half = None
            if len(sizes) > 1:
                half_w, half_h = sizes[1]
                shape = (planes, half_h, half_w, 3) if scene.rgb else (planes, half_h, half_w)
                half = np.lib.format.open_memmap(
                    Path(scratch) / "level1.npy", mode="w+", dtype=dtype, shape=shape
                )
            strips = math.ceil(height / rows_per_strip)

            def level_zero() -> Iterator[np.ndarray]:
                for plane in range(planes):
                    for top in range(0, height, rows_per_strip):
                        bottom = min(height, top + rows_per_strip)
                        strip = as_stored(reader.window(scene, plane, (0, top, width, bottom)))
                        if half is not None:
                            halved = _halved(strip)
                            half[plane, top // 2 : top // 2 + halved.shape[0]] = halved
                        yield strip
                        if progress is not None:
                            done = plane * strips + top // rows_per_strip + 1
                            progress(0.95 * done / (planes * strips))

            with tifffile.TiffWriter(target, bigtiff=True, ome=True) as tif:
                full = (height, width, 3) if scene.rgb else (planes, height, width)
                if first_level == 0:
                    tif.write(
                        (tile for strip in level_zero() for tile in _tiles(strip, pyramid.tile_px)),
                        shape=full,
                        dtype=dtype,
                        subifds=len(sizes) - 1,
                        metadata=metadata,
                        **options,
                    )
                else:
                    for _strip in level_zero():
                        pass
                if half is not None:
                    level = np.asarray(half)
                    for index in range(1, len(sizes)):
                        written = level[0] if scene.rgb else level
                        if index == first_level:
                            subifds = len(sizes) - 1 - index
                            tif.write(written, subifds=subifds, metadata=metadata, **options)
                        elif index > first_level:
                            tif.write(written, subfiletype=1, **options)
                        if index + 1 < len(sizes):
                            level = np.stack([_halved(np.asarray(plane)) for plane in level])
            half = level = None
        target.replace(out)
    finally:
        target.unlink(missing_ok=True)
    if progress is not None:
        progress(1.0)


@dataclass(frozen=True)
class OriginalScene:
    """Where a working copy's full-resolution pixels are: scene *scene* of the slide *source*,
    ``(width, height)`` *size*, *pixel_size_um* per pixel (None when nothing says)."""

    source: str
    scene: int
    size: tuple[int, int]
    pixel_size_um: float | None


@dataclass(frozen=True)
class HeldSlides:
    """How many slides a process keeps open for reading windows (opening one takes up to a
    second or two), the ones read last."""

    open_slides: int = 8


HELD_SLIDES = HeldSlides()
_held: OrderedDict[tuple[int, str, int, int], tuple[SlideReader, threading.Lock]] = OrderedDict()
_held_lock = threading.Lock()


@contextlib.contextmanager
def held_slide(original: OriginalScene) -> Iterator[tuple[SlideReader, Scene]]:
    """The open slide of *original* and its scene, read by one thread at a time; a slide
    missing or changed is refused, naming its path."""
    try:
        info = os.stat(original.source)
    except OSError as exc:
        raise RefusedError(
            f"The slide {original.source} that this section was added from is not there any "
            "more; its full-resolution pixels are read from it. Put it back where it was, or "
            "add the slide again from where it is now.",
            path=original.source,
        ) from exc
    key = (os.getpid(), original.source, info.st_size, info.st_mtime_ns)
    with _held_lock:
        held = _held.get(key)
        if held is not None:
            _held.move_to_end(key)
    if held is None:
        held = (open_slide(original.source), threading.Lock())
        with _held_lock:
            _held[key] = held
            while len(_held) > HELD_SLIDES.open_slides:
                closed, closing = _held.popitem(last=False)[1]
                with closing:
                    closed.close()
    reader, lock = held
    found = [scene for scene in reader.scenes if scene.index == original.scene]
    if not found or found[0].size != original.size:
        raise RefusedError(
            f"The slide {original.source} changed since this section was added: its scene "
            f"{original.scene} is not {original.size[0]} x {original.size[1]} px any more. "
            "Add the slide again.",
            path=original.source,
        )
    with lock:
        yield reader, found[0]
