"""Slide files: each scene of a CZI, ND2, LIF, VSI, SVS, NDPI, OME-TIFF or OME-Zarr as a section.

A slide holds several sections (scenes, or series) in one file of a format LangSlice does not
read directly. :func:`slide_scenes` lists a slide's sections and :func:`write_scene` writes one
as a pyramidal OME-TIFF: the scene's full resolution, its pixel size and channel names, and
levels halved down to :attr:`Pyramid.smallest_edge_px`. Everything after reads that file as
any other TIFF section.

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

import math
import re
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np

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
    """One slide format: the file name endings that mark it and the reader that opens it."""

    name: str
    suffixes: tuple[str, ...]
    reader: Reader


SLIDE_FORMATS: tuple[SlideFormat, ...] = (
    SlideFormat("Zeiss CZI", (".czi",), "bioio-czi"),
    SlideFormat("Nikon ND2", (".nd2",), "bioio-nd2"),
    SlideFormat("Leica LIF", (".lif",), "bioio-lif"),
    SlideFormat("OME-TIFF", (".ome.tif", ".ome.tiff", ".ome.btf"), "bioio-ome-tiff"),
    SlideFormat("OME-Zarr", (".ome.zarr", ".zarr"), "bioio-ome-zarr"),
    SlideFormat("Aperio SVS", (".svs",), "tiffslide"),
    SlideFormat("Hamamatsu NDPI", (".ndpi",), "tiffslide"),
    SlideFormat("Olympus VSI", (".vsi",), "bioio-bioformats"),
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


class SlideReader(Protocol):
    """An open slide: its scenes and their full-resolution rows."""

    scenes: list[Scene]

    def block_rows(self, scene: Scene) -> int:
        """The height of the blocks the file stores the scene in (rows read together)."""
        ...

    def rows(self, scene: Scene, plane: int, top: int, bottom: int) -> np.ndarray:
        """Rows ``top:bottom`` of plane *plane* (``(rows, width)``), or of the RGB scene
        (``(rows, width, 3)``)."""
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

    def rows(self, scene: Scene, plane: int, top: int, bottom: int) -> np.ndarray:
        block = self._data(scene, plane)[top:bottom]
        array = np.asarray(block.compute())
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

    def rows(self, scene: Scene, plane: int, top: int, bottom: int) -> np.ndarray:
        width = scene.size[0]
        region = self.slide.read_region((0, top), 0, (width, bottom - top), as_array=True)
        return np.asarray(region)[..., :3]

    def close(self) -> None:
        self.slide.close()


class PlainImage:
    """A PNG, JPEG or TIFF section image as one scene (a QuPath project's plain images)."""

    def __init__(self, path: str | Path) -> None:
        from langslice.core.sections.reading import read_pages, read_pixel_size_um

        self.pages = read_pages(path)
        first = np.asarray(self.pages[0])
        rgb = len(self.pages) == 1 and first.ndim == 3
        names = RGB_SCENE if rgb else tuple(f"ch{index + 1}" for index in range(len(self.pages)))
        self.scenes = [
            Scene(
                index=0,
                name=Path(path).stem,
                size=(int(first.shape[1]), int(first.shape[0])),
                channels=names,
                dtype=str(first.dtype),
                pixel_size_um=read_pixel_size_um(path),
            )
        ]

    def block_rows(self, scene: Scene) -> int:
        return scene.size[1]

    def rows(self, scene: Scene, plane: int, top: int, bottom: int) -> np.ndarray:
        page = np.asarray(self.pages[0 if scene.rgb else plane])[top:bottom]
        if scene.rgb:
            return page[..., :3] if page.shape[-1] >= 3 else np.repeat(page[..., :1], 3, -1)
        return page if page.ndim == 2 else page[..., 0]

    def close(self) -> None:
        """Nothing to close: the pages were read whole."""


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


def _as_stored(rows: np.ndarray) -> np.ndarray:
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


def write_scene(
    reader: SlideReader,
    scene: Scene,
    out: str | Path,
    *,
    pixel_size_um: float | None = None,
    progress: Callable[[float], None] | None = None,
    pyramid: Pyramid = PYRAMID,
) -> None:
    """Write *scene* as the pyramidal OME-TIFF *out*, one strip of rows in memory at a time.

    *pixel_size_um* replaces the size the file records (a QuPath project's own calibration);
    *progress* hears the fraction done. The file appears whole or not at all.
    """
    import tifffile

    out = Path(out)
    width, height = scene.size
    sizes = level_sizes(scene.size, pyramid)
    planes = 1 if scene.rgb else max(1, len(scene.channels))
    sample = 3 if scene.rgb else 1
    first = _as_stored(reader.rows(scene, 0, 0, min(height, 1)))
    dtype = first.dtype
    block = max(pyramid.tile_px, reader.block_rows(scene))
    rows_per_strip = max(block, pyramid.strip_rows)
    row_bytes = width * sample * dtype.itemsize
    rows_per_strip = max(pyramid.tile_px, min(rows_per_strip, pyramid.max_strip_bytes // row_bytes))
    rows_per_strip -= rows_per_strip % pyramid.tile_px
    size_um = pixel_size_um if pixel_size_um is not None else scene.pixel_size_um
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
                        strip = _as_stored(reader.rows(scene, plane, top, bottom))
                        if half is not None:
                            halved = _halved(strip)
                            half[plane, top // 2 : top // 2 + halved.shape[0]] = halved
                        yield from _tiles(strip, pyramid.tile_px)
                        if progress is not None:
                            done = plane * strips + top // rows_per_strip + 1
                            progress(0.95 * done / (planes * strips))

            with tifffile.TiffWriter(target, bigtiff=True, ome=True) as tif:
                full = (height, width, 3) if scene.rgb else (planes, height, width)
                tif.write(
                    level_zero(),
                    shape=full,
                    dtype=dtype,
                    subifds=len(sizes) - 1,
                    metadata=metadata,
                    **options,
                )
                if half is not None:
                    level = np.asarray(half)
                    for index in range(1, len(sizes)):
                        tif.write(level[0] if scene.rgb else level, subfiletype=1, **options)
                        if index + 1 < len(sizes):
                            level = np.stack([_halved(np.asarray(plane)) for plane in level])
            half = level = None
        target.replace(out)
    finally:
        target.unlink(missing_ok=True)
    if progress is not None:
        progress(1.0)
