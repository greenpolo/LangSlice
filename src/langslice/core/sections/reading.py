"""Section image reading, calibration tags, working copies and channel enhancement."""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES

Image.MAX_IMAGE_PIXELS = None

_RESAMPLE_LANCZOS = Image.Resampling.LANCZOS

DEFAULT_MAX_PIXELS = 12_000_000
DEFAULT_MAX_LONG_EDGE = 4096


_LENGTH_UM: dict[str, float] = {"nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}


def _unit_to_um(unit: str) -> float | None:
    text = unit.strip().lower()
    if not text:
        return 1.0
    if "µ" in text or "μ" in text or "micro" in text or text.startswith("u"):
        return 1.0
    return _LENGTH_UM.get(text)


def read_pixel_size_um(path: str | Path) -> float | None:
    """Micrometres per pixel of an image file, or None when it does not say.

    Three sources, in order: the OME-XML in the TIFF ImageDescription
    (``PhysicalSizeX`` plus its unit), ImageJ's calibration (``unit=`` with
    ``XResolution`` pixels per that unit), and ``XResolution`` with
    ``ResolutionUnit`` 3 (centimetre). Anything else (inch dpi or no unit,
    which editors write as 72/300 dpi placeholders; a PNG, a JPEG, a TIFF
    without resolution) answers None.
    """
    try:
        with Image.open(path) as handle:
            tags = dict(getattr(handle, "tag_v2", None) or {})
    except IMAGE_FAILURES:
        return None

    description = tags.get(270)
    if isinstance(description, str) and "PhysicalSizeX" in description:
        value = re.search(r'PhysicalSizeX="([-+0-9.eE]+)"', description)
        unit = re.search(r'PhysicalSizeXUnit="([^"]*)"', description)
        factor = _unit_to_um(unit.group(1) if unit else "")
        if value is not None and factor is not None:
            size = float(value.group(1)) * factor
            if size > 0:
                return size

    resolution, unit_code = tags.get(282), int(tags.get(296, 0) or 0)
    per_unit_um = 10000.0 if unit_code == 3 else None
    if isinstance(description, str) and description.startswith("ImageJ="):
        unit = re.search(r"^unit=(.+)$", description, re.MULTILINE)
        if unit is not None and unit.group(1).strip():
            per_unit_um = _unit_to_um(unit.group(1))
    if resolution is None or per_unit_um is None:
        return None
    try:
        pixels_per_unit = float(resolution)
    except (TypeError, ValueError):
        return None
    return per_unit_um / pixels_per_unit if pixels_per_unit > 0 else None


def normalize_image(image: Image.Image) -> Image.Image:
    """*image* as 8-bit RGB, the source untouched."""
    made = _grey_or_rgb(image)
    return made if made.mode == "RGB" else made.convert("RGB")


def _grey_or_rgb(image: Image.Image) -> Image.Image:
    """*image* as 8-bit grey or RGB, what :func:`normalize_image` makes RGB."""
    mode = image.mode
    if mode in ("RGB", "L"):
        return image
    if mode in ("I", "I;16", "I;16B", "I;32", "F"):
        return Image.fromarray(_stretched(np.asarray(image)))
    return image.convert("RGB")


@dataclass(frozen=True)
class Stretching:
    """How a page that is not 8-bit becomes 8-bit: its own minimum to 0 and maximum to 255,
    in float32, ``band_values`` samples at a time, so that a large page is never held whole
    as floats."""

    band_values: int = 1 << 20


STRETCHING = Stretching()


def _stretched(values: np.ndarray) -> np.ndarray:
    """*values* as 8-bit, stretched from its own range (zeros where it has none)."""
    out = np.zeros(values.shape, dtype=np.uint8)
    if not values.size:
        return out
    lo = float(np.asarray(values.min()).astype(np.float32))
    hi = float(np.asarray(values.max()).astype(np.float32))
    if not hi > lo:
        return out
    rows = max(1, STRETCHING.band_values // max(1, values[0].size))
    for top in range(0, values.shape[0], rows):
        band = values[top : top + rows].astype(np.float32)
        band -= lo
        band /= hi - lo
        band *= 255.0
        out[top : top + rows] = band.astype(np.uint8)
    return out


WORKING_MIN_EDGE = 1536
WORKING_MAX_EDGE = 3072

TiffAxes = Literal["YX", "YXS", "CYX"]


@dataclass(frozen=True)
class TiffSeries:
    """The first series of a TIFF that is read a pyramid level or a window at a time.

    *axes* ``YX`` or ``YXS`` is one grey or colour image; ``CYX`` is one plane per page (any
    three axes ending in ``YX``, as many planes as pages). *shapes* are its pyramid levels'
    shapes, the full resolution first; *pages* the file's page count.
    """

    axes: TiffAxes
    dtype: np.dtype
    shapes: tuple[tuple[int, ...], ...]
    pages: int

    def level_size(self, level: int) -> tuple[int, int]:
        """``(width, height)`` of pyramid level *level*."""
        shape = self.shapes[level]
        return (shape[2], shape[1]) if self.axes == "CYX" else (shape[1], shape[0])

    @property
    def size(self) -> tuple[int, int]:
        """The full resolution ``(width, height)``."""
        return self.level_size(0)

    def working_level(self, min_edge: int) -> int:
        """The smallest pyramid level whose long side is at least *min_edge* (else the full one)."""
        chosen = 0
        for level in range(1, len(self.shapes)):
            if max(self.level_size(level)) >= min_edge:
                chosen = level
        return chosen

    @property
    def plain(self) -> bool:
        """Whether its working copy is read from a level: one 8- or 16-bit grey or colour image."""
        if self.axes == "CYX" or self.dtype not in (np.uint8, np.uint16):
            return False
        return self.axes == "YX" or self.shapes[0][-1] in (3, 4)


@dataclass(frozen=True)
class WholeFile:
    """Any other image file, decoded whole: a PNG, a JPEG, a TIFF whose series is not cut."""

    size: tuple[int, int]
    pages: int


SectionFile = TiffSeries | WholeFile


def _tiff_series(path: Path) -> TiffSeries | WholeFile:
    import tifffile

    with tifffile.TiffFile(path) as handle:
        pages = len(handle.pages)
        series = handle.series[0] if handle.series else None
        if series is not None:
            axes = series.axes
            shapes = tuple(tuple(int(n) for n in level.shape) for level in series.levels)
            if axes in ("YX", "YXS"):
                return TiffSeries(axes, np.dtype(series.dtype), shapes, pages)
            if len(axes) == 3 and axes.endswith("YX") and pages > 1 and shapes[0][0] == pages:
                return TiffSeries("CYX", np.dtype(series.dtype), shapes, pages)
            size = (int(series.shape[axes.index("X")]), int(series.shape[axes.index("Y")]))
            return WholeFile(size, max(1, pages))
    with Image.open(path) as image:
        return WholeFile((int(image.size[0]), int(image.size[1])), max(1, pages))


@functools.lru_cache(maxsize=1024)
def _described(path: Path, _stamp: tuple[int, int]) -> SectionFile:
    if path.suffix.lower() in (".tif", ".tiff"):
        return _tiff_series(path)
    with Image.open(path) as image:
        return WholeFile((int(image.size[0]), int(image.size[1])), 1)


def section_file(path: str | Path) -> SectionFile:
    """What *path* holds, from its header (kept while the file's size and time stay)."""
    held = Path(path)
    info = held.stat()
    return _described(held, (info.st_size, info.st_mtime_ns))


def file_size(path: str | Path) -> tuple[int, int]:
    """The image file's full-resolution ``(width, height)``, from its header."""
    return section_file(path).size


def page_count(path: str | Path) -> int:
    """How many pages :func:`read_pages` would return, without decoding them."""
    return section_file(path).pages


def _level_array(path: str | Path, level: int) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(path) as handle:
        return np.asarray(handle.series[0].levels[level].asarray())


def read_working_image(
    path: str | Path,
    min_edge: int = WORKING_MIN_EDGE,
    max_edge: int = WORKING_MAX_EDGE,
) -> tuple[Image.Image, float]:
    """``(8-bit RGB image, file pixels per image pixel)`` for one section file.

    A plain TIFF (:attr:`TiffSeries.plain`) is read at its smallest pyramid level at least
    *min_edge* long, a JPEG through PIL's draft decode; what is longer than *max_edge* is
    downsampled.
    """
    found = section_file(path)
    if isinstance(found, TiffSeries) and found.plain:
        level = _level_array(path, found.working_level(min_edge))
        image = _working_rgb(_page_picture(level), max_edge)
        return image, found.size[0] / float(image.width)
    with Image.open(path) as handle:
        full_width = handle.size[0]
        if handle.format == "JPEG":
            handle.draft("RGB", (max_edge, max_edge))
        handle.load()
        image = _working_rgb(handle, max_edge)
        if image is handle:
            image = handle.copy()
    return image, full_width / float(image.width)


def working_size(
    path: str | Path,
    *,
    min_edge: int = WORKING_MIN_EDGE,
    max_edge: int = WORKING_MAX_EDGE,
) -> tuple[tuple[int, int], float] | None:
    """``((width, height), file pixels per working pixel)`` :func:`read_working_image` would give.

    Read from the header of a TIFF, PNG or JPEG; None for anything else.
    """
    try:
        found = section_file(path)
        if isinstance(found, TiffSeries) and found.plain:
            size = found.level_size(found.working_level(min_edge))
        else:
            with Image.open(path) as handle:
                if handle.format == "JPEG":
                    handle.draft("RGB", (max_edge, max_edge))
                size = (int(handle.size[0]), int(handle.size[1]))
    except IMAGE_FAILURES:
        return None
    size = within_edge(size, max_edge)
    return size, found.size[0] / float(size[0])


def within_edge(size: tuple[int, int], max_edge: int = WORKING_MAX_EDGE) -> tuple[int, int]:
    """*size* scaled down, aspect kept, to at most *max_edge* on its long side."""
    if max(size) <= max_edge:
        return size
    scale = max_edge / float(max(size))
    return (max(1, round(size[0] * scale)), max(1, round(size[1] * scale)))


def _working_rgb(image: Image.Image, max_edge: int) -> Image.Image:
    """*image* as 8-bit RGB no longer than *max_edge*. A grey image is downsampled before it
    is made RGB, which gives the same pixels: each plane of its RGB copy is the grey one."""
    return normalize_image(_within(_grey_or_rgb(image), max_edge))


def _within(image: Image.Image, max_edge: int) -> Image.Image:
    """*image*, downsampled when it is longer than *max_edge*."""
    if max(image.size) <= max_edge:
        return image
    scale = max_edge / float(max(image.size))
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, _RESAMPLE_LANCZOS, reducing_gap=3.0)


def read_pages(path: str | Path) -> list[np.ndarray]:
    """Every page of an image file: one array per page of a multi-page TIFF, else one."""
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as handle:
            pages = [np.asarray(page.asarray()) for page in handle.pages]
        if pages:
            return pages
    with Image.open(path) as handle:
        return [np.asarray(handle)]


def _page_picture(page: np.ndarray) -> Image.Image:
    """One page as an 8-bit grey, RGB or RGBA image."""
    array = np.asarray(page)
    if array.dtype == np.bool_:
        array = array.astype(np.uint8) * 255
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (3, 4)):
        raise ValueError(f"Unsupported page shape {array.shape}")
    return Image.fromarray(array if array.dtype == np.uint8 else _stretched(array))


def _page_channel(page: np.ndarray) -> np.ndarray:
    """One page as one 8-bit channel (a colour page as its luminance)."""
    picture = _page_picture(page)
    if picture.mode != "L":
        picture = normalize_image(picture).convert("L")
    return np.asarray(picture, dtype=np.uint8)


def read_working_pages(
    path: str | Path,
    min_edge: int = WORKING_MIN_EDGE,
    max_edge: int = WORKING_MAX_EDGE,
) -> tuple[list[np.ndarray], float]:
    """``(pages, file pixels per page pixel)`` of one section file, working size.

    A single-page file gives :func:`read_working_image`'s RGB array. A multi-page file gives
    one 8-bit 2D array per page, read from a ``CYX`` pyramid's smallest level at least
    *min_edge* long, else decoded page by page and downsampled to *max_edge*.
    """
    found = section_file(path)
    if found.pages <= 1:
        image, factor = read_working_image(path, min_edge, max_edge)
        return [np.asarray(image)], factor
    if isinstance(found, TiffSeries) and found.axes == "CYX" and len(found.shapes) > 1:
        level = _level_array(path, found.working_level(min_edge))
        pages = [_page_channel(plane) for plane in level]
    else:
        import tifffile

        with tifffile.TiffFile(path) as handle:
            pages = [
                _shrink_channel(_page_channel(np.asarray(page.asarray())), max_edge)
                for page in handle.pages
            ]
    return pages, found.size[0] / float(pages[0].shape[1])


def _shrink_channel(channel: np.ndarray, max_edge: int) -> np.ndarray:
    if max(channel.shape) <= max_edge:
        return channel
    scale = max_edge / float(max(channel.shape))
    size = (max(1, round(channel.shape[1] * scale)), max(1, round(channel.shape[0] * scale)))
    resized = Image.fromarray(channel).resize(size, _RESAMPLE_LANCZOS, reducing_gap=3.0)
    return np.asarray(resized, dtype=np.uint8)


RGB_CHANNEL_NAMES = ("red", "green", "blue")


def channel_planes(
    pages: list[np.ndarray],
    names: list[str] | None = None,
) -> tuple[tuple[str, ...], list[np.ndarray]]:
    """``(names, 8-bit 2D planes)``: the raw channels of one section.

    One colour page is its red, green and blue planes (one ``gray`` plane when
    the three are identical); several pages are one plane each, named by
    *names* when given one per page, else ``ch1``, ``ch2``...
    """
    if len(pages) == 1:
        array = np.asarray(pages[0])
        if array.ndim == 2:
            return ("gray",), [_page_channel(array)]
        rgb = np.asarray(normalize_image(_page_picture(array)), dtype=np.uint8)
        planes = [np.ascontiguousarray(rgb[..., index]) for index in range(3)]
        if np.array_equal(planes[0], planes[1]) and np.array_equal(planes[1], planes[2]):
            return ("gray",), [planes[0]]
        return RGB_CHANNEL_NAMES, planes
    planes = [_page_channel(page) for page in pages]
    if names is not None and len(names) == len(planes):
        return tuple(str(name) for name in names), planes
    return tuple(f"ch{index + 1}" for index in range(len(planes))), planes


@dataclass(frozen=True)
class IntensityRange:
    """How one page's FILE intensities map onto its 8-bit working planes.

    *low* becomes 0 and *high* 255 (an 8-bit page as it is; a 16-bit, integer
    or float one from its own minimum to maximum). *dtype* is the file's sample type.
    """

    dtype: str
    low: float
    high: float


def _intensity_range(dtype: np.dtype, low: float, high: float) -> IntensityRange:
    if not high > low:
        high = low + 1.0
    return IntensityRange(str(dtype), float(low), float(high))


def _array_range(page: np.ndarray) -> IntensityRange:
    """The stretch applied to *page*: identity for 8-bit and boolean, else its own range."""
    array = np.asarray(page)
    if array.dtype == np.bool_:
        return _intensity_range(array.dtype, 0.0, 1.0)
    if array.dtype == np.uint8:
        return _intensity_range(array.dtype, 0.0, 255.0)
    low, high = float(array.min()), float(array.max())
    return _intensity_range(array.dtype, low, high)


def _pil_range(image: Image.Image) -> IntensityRange:
    if image.mode in ("I", "I;16", "I;16B", "I;32", "F"):
        array = np.asarray(image)
        low, high = float(array.min()), float(array.max())
        return _intensity_range(array.dtype, low, high)
    if image.mode == "1":
        return _intensity_range(np.dtype(np.bool_), 0.0, 1.0)
    return _intensity_range(np.dtype(np.uint8), 0.0, 255.0)


def working_intensity_ranges(
    path: str | Path,
    min_edge: int = WORKING_MIN_EDGE,
) -> list[IntensityRange]:
    """One :class:`IntensityRange` per page :func:`read_working_pages` reads.

    It decodes the level or page the working copy is drawn from, so callers
    cache it. A single-page file gives one range, shared by its colour planes.
    """
    found = section_file(path)
    if isinstance(found, TiffSeries):
        if found.pages <= 1 and found.plain:
            return [_array_range(_level_array(path, found.working_level(min_edge)))]
        if found.pages > 1 and found.axes == "CYX" and len(found.shapes) > 1:
            level = _level_array(path, found.working_level(min_edge))
            return [_array_range(plane) for plane in level]
    if found.pages <= 1:
        with Image.open(path) as handle:
            return [_pil_range(handle)]
    import tifffile

    with tifffile.TiffFile(path) as handle:
        return [_array_range(np.asarray(page.asarray())) for page in handle.pages]


FRAME_MARGIN = 0.06


def mask_box(
    size: tuple[int, int], mask: np.ndarray, *, margin: float = FRAME_MARGIN
) -> tuple[int, int, int, int] | None:
    """The bounding box of *mask* (any resolution, scaled onto *size*) plus *margin*.

    None when the mask is empty or the box would be degenerate.
    """
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    height, width = mask.shape[:2]
    scale_x, scale_y = size[0] / float(width), size[1] / float(height)
    x0, x1 = float(xs.min()) * scale_x, (float(xs.max()) + 1.0) * scale_x
    y0, y1 = float(ys.min()) * scale_y, (float(ys.max()) + 1.0) * scale_y
    pad = margin * max(x1 - x0, y1 - y0)
    box = (
        max(0, int(x0 - pad)),
        max(0, int(y0 - pad)),
        min(size[0], int(round(x1 + pad))),
        min(size[1], int(round(y1 + pad))),
    )
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None
    return box


def prepared_size(
    size: tuple[int, int],
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_long_edge: int = DEFAULT_MAX_LONG_EDGE,
) -> tuple[int, int]:
    """*size* shrunk, aspect kept, to at most *max_pixels* and *max_long_edge*; never enlarged."""
    if max_pixels <= 0 or max_long_edge <= 0:
        raise ValueError("max_pixels and max_long_edge must be positive")
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    pixel_scale = math.sqrt(min(1.0, max_pixels / float(width * height)))
    edge_scale = min(1.0, max_long_edge / float(max(width, height)))
    scale_factor = min(1.0, pixel_scale, edge_scale)
    if scale_factor >= 0.999999:
        return width, height
    return (
        max(1, int(math.floor(width * scale_factor))),
        max(1, int(math.floor(height * scale_factor))),
    )
