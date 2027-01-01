"""Slide files: each scene of a CZI, ND2, LIF, VSI, SVS, NDPI, OME-TIFF or OME-Zarr as a section.

bioio's plugins read CZI, ND2, LIF, OME-TIFF and OME-Zarr, ``tiffslide`` reads SVS and NDPI, and
Bio-Formats (``bioio-bioformats``, on a Java runtime fetched on first use) reads VSI; an ND2's
and an OME-TIFF's windows are read through ``nd2`` and ``tifffile`` themselves (:class:`Nd2Frames`,
:class:`TiffImages`). :func:`write_scene` writes a scene as a pyramidal OME-TIFF, whole or from
its working level down (a working copy, whose full resolution is read from the slide through
:func:`held_slide`).
"""

from __future__ import annotations

import collections
import contextlib
import importlib
import math
import os
import re
import shutil
import threading
import weakref
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import cv2
import numpy as np

from langslice.core.refusal import RefusedError
from langslice.core.sections.reading import PLAIN_DTYPES, WORKING_MIN_EDGE
from langslice.runtime.files import scratch_folder

if TYPE_CHECKING:
    from bioio import BioImage
    from bioio_base.dimensions import Dimensions

Reader = Literal[
    "bioio-czi",
    "bioio-nd2",
    "bioio-lif",
    "bioio-ome-tiff",
    "bioio-ome-zarr",
    "tiffslide",
    "bioio-bioformats",
]


@dataclass(frozen=True)
class SlideFormat:
    """A slide format: its name endings and its reader."""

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
WINDOWED_BIOIO: tuple[Reader, ...] = ("bioio-czi", "bioio-lif", "bioio-ome-zarr")
"""The bioio readers that read a window about as fast as a converted OME-TIFF."""
SLIDE_SUFFIXES: tuple[str, ...] = tuple(s for f in SLIDE_FORMATS for s in f.suffixes)
CONVERTED_SUFFIX = ".ome.tif"
EXTRA_SCENE = re.compile(r"(?i)\b(label|macro|overview|thumbnail|preview|slide ?preview)\b")


@dataclass(frozen=True)
class Pyramid:
    """How a scene is written: ``tile_px`` tiles, levels halved down to ``smallest_edge_px``,
    ``strip_rows`` full-resolution rows read at a time (at least the reader's block, at most
    ``max_strip_bytes``), colour as JPEG at ``jpeg_quality``, anything else zlib-differenced."""

    tile_px: int = 512
    smallest_edge_px: int = 1024
    strip_rows: int = 2048
    max_strip_bytes: int = 768 * 1024 * 1024
    jpeg_quality: int = 90


PYRAMID = Pyramid()


def slide_format(path: str | Path) -> SlideFormat | None:
    """The slide format *path* is in, by its name; None for anything else."""
    name = Path(path).name.lower()
    return next((found for found in SLIDE_FORMATS if name.endswith(found.suffixes)), None)


def slide_stem(path: str | Path) -> str:
    """*path*'s file name without its slide suffix (``a.ome.tif`` -> ``a``), else its stem."""
    name = Path(path).name
    found = slide_format(name)
    for suffix in found.suffixes if found is not None else ():
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def is_slide(path: str | Path) -> bool:
    """Whether *path* is a slide to convert: a slide format, except an OME-TIFF read as it is
    (one image of 8- or 16-bit ``YX``, ``YXS`` or ``CYX`` planes)."""
    found = slide_format(path)
    if found is None or found.name != "OME-TIFF":
        return found is not None
    import tifffile

    try:
        with tifffile.TiffFile(path) as handle:
            (series,) = handle.series
            plain = series.axes in {"YX", "YXS", "CYX"}
            return not (plain and series.dtype in PLAIN_DTYPES)
    except (OSError, ValueError, tifffile.TiffFileError):
        return True


RGB_SCENE = ("rgb",)


@dataclass(frozen=True)
class Scene:
    """One section of a slide: the file's own scene or series number (QuPath's ``--series``),
    its full-resolution ``(width, height)``, each plane's name (:data:`RGB_SCENE` for colour),
    sample type and recorded pixel size."""

    index: int
    name: str
    size: tuple[int, int]
    channels: tuple[str, ...]
    dtype: str
    pixel_size_um: float | None

    @property
    def rgb(self) -> bool:
        return self.channels == RGB_SCENE

    @property
    def planes(self) -> int:
        """How many planes the scene is written as: one for colour, else one per channel."""
        return 1 if self.rgb else max(1, len(self.channels))


Box = tuple[int, int, int, int]


class SlideReader(Protocol):
    """An open slide: its scenes, their full-resolution windows, and whether a window reads
    about as fast as a converted OME-TIFF's (*windows*: a working copy is kept, else a full
    copy)."""

    scenes: list[Scene]
    windows: bool

    def block_rows(self, scene: Scene, /) -> int:
        """The height of the blocks the file stores the scene in."""
        ...

    def window(self, scene: Scene, plane: int, box: Box, /) -> np.ndarray:
        """Plane *plane*'s pixels in *box* ``(rows, cols)``, or the colour scene's ``(rows,
        cols, 3)``."""
        ...

    def close(self) -> None: ...


class _LazyPlane(Protocol):
    """A plane bioio reads lazily (a dask array, which dask leaves untyped)."""

    @property
    def chunks(self) -> tuple[tuple[int, ...], ...]: ...

    def __getitem__(self, rows_cols: tuple[slice, slice], /) -> _LazyPlane: ...

    def compute(self) -> np.ndarray: ...


@dataclass(frozen=True)
class BioFormatsCache:
    """Bio-Formats' libraries are ``envs/ome/formats-gpl/<key>`` under scyjava's cache, a
    finished one holding ``lock_file``; ``guard`` is held while they are checked."""

    environments: tuple[str, ...] = ("envs", "ome", "formats-gpl")
    lock_file: str = "jgo.lock.toml"
    guard: str = "langslice-bioformats.lock"


BIOFORMATS_CACHE = BioFormatsCache()


def _open_with_java(open_image: Callable[[], BioImage]) -> BioImage:
    """*open_image* run once a library folder whose download was cut short is removed, so it
    is fetched again whole (Java not started yet: under the cache's file lock)."""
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


class DirectWindows(Protocol):
    """A slide's full-resolution windows read by its format's own library, past bioio."""

    def window(self, scene: Scene, plane: int, box: Box, /) -> np.ndarray: ...

    def close(self) -> None: ...


class Nd2Frames:
    """An uncompressed ND2's frames as ``nd2`` memory-maps them: a window is sliced out of its
    frame (bioio-nd2 copies the whole frame, every channel, for each window it reads). The file
    is closed with the reader, or as Python exits."""

    def __init__(self, path: str | Path) -> None:
        import nd2

        self.handle = nd2.ND2File(path)
        weakref.finalize(self, self.handle.close)
        loops = self.handle.loop_indices
        self.frame_at = {
            (at.get("P", 0), at.get("T", 0), at.get("Z", 0)): i for i, at in enumerate(loops)
        }
        self.looped_channels = any("C" in at for at in loops)
        self.middle_z = self.handle.sizes.get("Z", 1) // 2
        self.channels = self.handle.attributes.channelCount or 1
        self.components = self.handle.components_per_channel

    @staticmethod
    def opened(path: str | Path, scenes: list[Scene]) -> Nd2Frames | None:
        """*path*'s frames; None where a window would decode a whole frame (a JPEG 2000 or
        compressed ND2), a channel is a loop of its own, or a scene of *scenes* (one per
        position) has no frame of its size."""
        found = Nd2Frames(path)
        attributes = found.handle.attributes
        size = (attributes.widthPx, attributes.heightPx)
        framed = all(
            scene.size == size and (scene.index, 0, found.middle_z) in found.frame_at
            for scene in scenes
        )
        stored = attributes.compressionType
        if found.handle.is_legacy or stored not in {None, "none"} or found.looped_channels:
            framed = False
        if not framed:
            found.close()
            return None
        return found

    def window(self, scene: Scene, plane: int, box: Box, /) -> np.ndarray:
        x0, y0, x1, y1 = box
        index = self.frame_at[scene.index, 0, self.middle_z]
        width, height = scene.size
        frame = np.asarray(self.handle.read_frame(index)).reshape(
            self.channels, height, width, self.components
        )
        if scene.rgb:
            return np.array(frame[0, y0:y1, x0:x1, :3])
        channel, component = divmod(plane, self.components)
        return np.array(frame[channel, y0:y1, x0:x1, component])

    def close(self) -> None:
        self.handle.close()


class TiffImages:
    """An OME-TIFF's images through ``tifffile``: a window reads the tiles or strips it covers
    (bioio-ome-tiff decodes the whole plane for each window it reads)."""

    def __init__(self, path: str | Path) -> None:
        import tifffile

        self.handle = tifffile.TiffFile(path, is_mmstack=False)

    @staticmethod
    def opened(path: str | Path, scenes: list[Scene]) -> TiffImages | None:
        """*path*'s images; None unless they are *scenes*, one to one and of the same sizes."""
        found = TiffImages(path)
        series = found.handle.series
        sizes = [dict(zip(item.axes, item.shape, strict=True)) for item in series]
        if [(size.get("X"), size.get("Y")) for size in sizes] != [scene.size for scene in scenes]:
            found.close()
            return None
        return found

    def window(self, scene: Scene, plane: int, box: Box, /) -> np.ndarray:
        import zarr

        x0, y0, x1, y1 = box
        series = self.handle.series[scene.index]
        picked: dict[str, int | slice] = {
            "Y": slice(y0, y1),
            "X": slice(x0, x1),
            "S": slice(None),
            "C": 0 if scene.rgb else plane,
        }
        index = tuple(
            picked.get(axis, size // 2 if axis == "Z" else 0)
            for axis, size in zip(series.axes, series.shape, strict=True)
        )
        store = series.aszarr(level=0)
        try:
            array = np.asarray(zarr.open_array(store, mode="r")[index])
        finally:
            store.close()
        return array[..., :3] if scene.rgb else array

    def close(self) -> None:
        self.handle.close()


class BioioSlide:
    """A slide read through bioio: each scene's middle Z plane at the first time point (a CZI's
    blue, green, red colour samples turned to red, green, blue), an uncompressed ND2's and an
    OME-TIFF's windows through :class:`Nd2Frames` and :class:`TiffImages`."""

    def __init__(self, path: str | Path, kind: Reader) -> None:
        from bioio import BioImage
        from bioio_base.exceptions import UnsupportedFileFormatError

        self.bgr = kind == "bioio-czi"
        reader: Any = importlib.import_module(kind.replace("-", "_")).Reader

        def opened() -> BioImage:
            return BioImage(str(path), reader=reader)

        try:
            self.image = opened() if kind != "bioio-bioformats" else _open_with_java(opened)
        except UnsupportedFileFormatError as exc:
            raise ValueError(f"{Path(path).name} could not be opened with {kind}") from exc
        names: list[str] = []
        if kind == "bioio-ome-tiff":
            names = [str(image.name or "") for image in self.image.ome_metadata.images]
        self.scenes: list[Scene] = []
        for index, scene_id in enumerate(self.image.scenes):
            self.image.set_scene(index)
            dims = self._dims()
            rgb = "S" in dims.order and dims.S in {3, 4}
            channels = tuple(str(name) for name in self.image.channel_names or ())
            size_x = self._pixel_size_x()
            self.scenes.append(
                Scene(
                    index=index,
                    name=names[index] if index < len(names) and names[index] else str(scene_id),
                    size=(int(dims.X), int(dims.Y)),
                    channels=RGB_SCENE if rgb else channels[: dims.C],
                    dtype=str(self.image.dtype),
                    pixel_size_um=float(size_x) if size_x else None,
                )
            )
        self.direct: DirectWindows | None = None
        if kind == "bioio-nd2":
            self.direct = Nd2Frames.opened(path, self.scenes)
        elif kind == "bioio-ome-tiff":
            self.direct = TiffImages.opened(path, self.scenes)
        self.windows = kind in WINDOWED_BIOIO or self.direct is not None

    def _dims(self) -> Dimensions:
        """The current scene's dimensions (bioio's own annotation of them does not resolve)."""
        from bioio_base.dimensions import Dimensions

        if not isinstance(self.image.dims, Dimensions):
            raise TypeError("bioio gave no dimensions for the scene")
        return self.image.dims

    def _pixel_size_x(self) -> float | None:
        from bioio_base.types import PhysicalPixelSizes

        if not isinstance(self.image.physical_pixel_sizes, PhysicalPixelSizes):
            return None
        return self.image.physical_pixel_sizes.X

    def _data(self, scene: Scene, plane: int) -> _LazyPlane:
        self.image.set_scene(scene.index)
        dims = self._dims()
        order = dims.order
        selected = {"T": 0, "Z": dims.Z // 2 if "Z" in order else 0}
        selected = {axis: at for axis, at in selected.items() if axis in order}
        if "C" in order:
            selected["C"] = 0 if scene.rgb else plane
        return self.image.get_image_dask_data("YXS" if scene.rgb else "YX", **selected)

    def block_rows(self, scene: Scene, /) -> int:
        chunks = self._data(scene, 0).chunks
        return max(chunks[0]) if chunks and chunks[0] else PYRAMID.tile_px

    def window(self, scene: Scene, plane: int, box: Box, /) -> np.ndarray:
        if self.direct is not None:
            return self.direct.window(scene, plane, box)
        x0, y0, x1, y1 = box
        array = np.asarray(self._data(scene, plane)[y0:y1, x0:x1].compute())
        if not scene.rgb:
            return array
        return array[..., 2::-1] if self.bgr else array[..., :3]

    def close(self) -> None:
        """Close the file a direct reader holds open (bioio's own open it for each read)."""
        if self.direct is not None:
            self.direct.close()


class TiffSlide:
    """An Aperio SVS or Hamamatsu NDPI scan through tiffslide: one RGB scene, its main image."""

    windows = True

    def __init__(self, path: str | Path) -> None:
        import tiffslide

        self.slide = tiffslide.TiffSlide(str(path))
        width, height = self.slide.dimensions
        mpp = self.slide.properties.get("tiffslide.mpp-x")
        size_um = float(mpp) if mpp else None
        self.scenes = [
            Scene(0, Path(path).stem, (int(width), int(height)), RGB_SCENE, "uint8", size_um)
        ]

    def block_rows(self, _scene: Scene, /) -> int:
        return PYRAMID.tile_px

    def window(self, _scene: Scene, _plane: int, box: Box, /) -> np.ndarray:
        x0, y0, x1, y1 = box
        region = self.slide.read_region((x0, y0), 0, (x1 - x0, y1 - y0), as_array=True)
        return np.asarray(region)[..., :3]

    def close(self) -> None:
        self.slide.close()


class PlainImage:
    """A PNG, JPEG or TIFF section image as one scene (a QuPath project's plain images), read a
    window at a time where the file allows it."""

    windows = True

    def __init__(self, path: str | Path) -> None:
        from langslice.core.sections.reading import read_pixel_size_um, section_file

        self.path = Path(path)
        pages = self._pages((0, 0, 1, 1))
        rgb = len(pages) == 1 and pages[0].ndim == 3
        names = RGB_SCENE if rgb else tuple(f"ch{index + 1}" for index in range(len(pages)))
        size_um = read_pixel_size_um(path)
        self.scenes = [
            Scene(0, self.path.stem, section_file(path).size, names, str(pages[0].dtype), size_um)
        ]

    def _pages(self, box: Box) -> list[np.ndarray]:
        from langslice.core.sections.native import read_region

        return read_region(self.path, box).pages

    def block_rows(self, scene: Scene, /) -> int:
        return scene.size[1]

    def window(self, scene: Scene, plane: int, box: Box, /) -> np.ndarray:
        page = np.asarray(self._pages(box)[0 if scene.rgb else plane])
        if scene.rgb:
            return page[..., :3] if page.shape[-1] >= 3 else np.repeat(page[..., :1], 3, -1)
        return page if page.ndim == 2 else page[..., 0]

    def close(self) -> None:
        """Nothing to close: each window opens the file."""


def open_slide(path: str | Path) -> SlideReader:
    """*path* opened by its format's reader: a slide, or a PNG, JPEG or TIFF section image as
    one scene (``ValueError`` for anything else)."""
    from langslice.core.sections.discovery import IMAGE_EXTENSIONS

    found = slide_format(path)
    if found is not None:
        return TiffSlide(path) if found.reader == "tiffslide" else BioioSlide(path, found.reader)
    if Path(path).suffix.lower() in IMAGE_EXTENSIONS:
        return PlainImage(path)
    raise ValueError(f"{path} is not a slide or section image LangSlice reads")


def section_scenes(scenes: list[Scene]) -> list[Scene]:
    """The scenes that are sections: not a slide's label, macro, overview or thumbnail (all of
    them when that leaves none)."""
    return [scene for scene in scenes if not EXTRA_SCENE.search(scene.name)] or list(scenes)


def as_stored(rows: np.ndarray) -> np.ndarray:
    """Rows as 8 or 16 bits in the machine's byte order (other samples clipped into 16 bits)."""
    if not rows.dtype.isnative:
        rows = rows.astype(rows.dtype.newbyteorder("="))
    if rows.dtype == np.bool_:
        return rows.astype(np.uint8) * 255
    if rows.dtype in PLAIN_DTYPES:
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


def working_level(sizes: list[tuple[int, int]], min_edge: int = WORKING_MIN_EDGE) -> int:
    """The smallest of :func:`level_sizes` at least *min_edge* long (0 when none is): the level
    a section's working copy is read at."""
    return max((index for index, size in enumerate(sizes) if max(size) >= min_edge), default=0)


def _tiff_options(
    scene: Scene, dtype: np.dtype[Any], size_um: float | None, pyramid: Pyramid
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(OME metadata, tifffile write options)`` of a converted scene."""
    metadata: dict[str, Any] = {"axes": "YXS" if scene.rgb else "CYX", "Name": scene.name}
    if size_um:
        metadata.update(
            PhysicalSizeX=size_um,
            PhysicalSizeXUnit="\u00b5m",
            PhysicalSizeY=size_um,
            PhysicalSizeYUnit="\u00b5m",
        )
    if not scene.rgb:
        names = list(scene.channels) or [f"ch{index + 1}" for index in range(scene.planes)]
        metadata["Channel"] = {"Name": names[: scene.planes]}
    codec: dict[str, Any] = (
        {"compression": "jpeg", "compressionargs": {"level": pyramid.jpeg_quality}}
        if scene.rgb and dtype == np.uint8
        else {"compression": "zlib", "predictor": True}
    )
    tile = (pyramid.tile_px, pyramid.tile_px)
    return metadata, {"tile": tile, "photometric": "rgb" if scene.rgb else "minisblack", **codec}


def _strips(
    reader: SlideReader,
    scene: Scene,
    rows: int,
    half: np.ndarray | None,
    progress: Callable[[float], None] | None,
) -> Iterator[np.ndarray]:
    """Each strip of *rows* full-resolution rows of every plane, in order, written into *half*
    at half size as it is read; *progress* hears the fraction read."""
    width, height = scene.size
    strips = math.ceil(height / rows)
    for plane in range(scene.planes):
        for top in range(0, height, rows):
            strip = as_stored(reader.window(scene, plane, (0, top, width, min(height, top + rows))))
            if half is not None:
                halved = _halved(strip)
                half[plane, top // 2 : top // 2 + halved.shape[0]] = halved
            yield strip
            if progress is not None:
                progress(0.95 * (plane * strips + top // rows + 1) / (scene.planes * strips))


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
    """Write *scene* as the pyramidal OME-TIFF *out*, whole or not at all, a strip of rows in
    memory at a time: the levels from *first_level* down (0: full resolution), at
    *pixel_size_um* in place of the recorded size; *progress* hears the fraction done."""
    import tifffile

    out = Path(out)
    width, height = scene.size
    sizes = level_sizes(scene.size, pyramid)
    dtype = as_stored(reader.window(scene, 0, (0, 0, width, min(height, 1)))).dtype
    row_bytes = width * (3 if scene.rgb else 1) * dtype.itemsize
    rows = max(pyramid.tile_px, reader.block_rows(scene), pyramid.strip_rows)
    rows = max(pyramid.tile_px, min(rows, pyramid.max_strip_bytes // row_bytes))
    rows -= rows % pyramid.tile_px
    size_um = pixel_size_um if pixel_size_um is not None else scene.pixel_size_um
    if size_um:
        size_um *= width / float(sizes[first_level][0])
    metadata, options = _tiff_options(scene, dtype, size_um, pyramid)
    out.parent.mkdir(parents=True, exist_ok=True)
    target = out.with_name(f".{out.name}.part")
    tile = pyramid.tile_px
    try:
        with scratch_folder(".converting-", out.parent) as scratch:
            half: np.ndarray | None = None
            if len(sizes) > 1:
                half_w, half_h = sizes[1]
                shape = (scene.planes, half_h, half_w) + ((3,) if scene.rgb else ())
                half = np.memmap(Path(scratch) / "level1", dtype=dtype, mode="w+", shape=shape)
            strips = _strips(reader, scene, rows, half, progress)
            with tifffile.TiffWriter(target, bigtiff=True, ome=True) as tif:
                if first_level == 0:
                    tif.write(
                        (
                            strip[at : at + tile, left : left + tile]
                            for strip in strips
                            for at in range(0, strip.shape[0], tile)
                            for left in range(0, width, tile)
                        ),
                        shape=(height, width, 3) if scene.rgb else (scene.planes, height, width),
                        dtype=dtype,
                        subifds=len(sizes) - 1,
                        metadata=metadata,
                        **options,
                    )
                else:
                    collections.deque(strips, maxlen=0)
                level = np.zeros(0) if half is None else np.asarray(half)
                for index in range(1, len(sizes)):
                    written = level[0] if scene.rgb else level
                    if index == first_level:
                        subifds = len(sizes) - 1 - index
                        tif.write(written, subifds=subifds, metadata=metadata, **options)
                    elif index > first_level:
                        tif.write(written, subfiletype=1, **options)
                    if index + 1 < len(sizes):
                        level = np.stack([_halved(np.asarray(plane)) for plane in level])
            del half, level, strips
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


OPEN_SLIDES = 8
_held: collections.OrderedDict[tuple[int, str, int, int], tuple[SlideReader, threading.Lock]] = (
    collections.OrderedDict()
)
_held_lock = threading.Lock()


def close_held_slides() -> None:
    """Close every slide held open for reads, so its file can be moved or deleted (Windows keeps
    an open file in place); the next read opens it again."""
    with _held_lock:
        held = list(_held.values())
        _held.clear()
    for reader, lock in held:
        with lock:
            reader.close()


@contextlib.contextmanager
def held_slide(original: OriginalScene) -> Generator[tuple[SlideReader, Scene]]:
    """The open slide of *original* (the :data:`OPEN_SLIDES` read last stay open) and its scene,
    read by one thread at a time; a slide missing or changed is refused, naming its path."""
    try:
        info = Path(original.source).stat()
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
            while len(_held) > OPEN_SLIDES:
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
