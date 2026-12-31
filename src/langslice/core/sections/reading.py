"""Section image files: their headers, pixel sizes, working copies and intensity ranges."""

from __future__ import annotations

import functools
import math
import numbers
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES

Image.MAX_IMAGE_PIXELS = None

WORKING_MIN_EDGE = 1536
WORKING_MAX_EDGE = 3072
MAX_RENDER_PIXELS = 12_000_000
RGB_CHANNEL_NAMES = ("red", "green", "blue")
STRETCH_BAND_VALUES = 1 << 20
PLAIN_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
WIDE_MODES = ("I", "I;16", "I;16B", "I;32", "F")
FRAME_MARGIN = 0.06
_LENGTH_UM: dict[str, float] = {"nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}


def _unit_um(unit: str) -> float | None:
    text = unit.strip().lower()
    if not text or "µ" in text or "μ" in text or "micro" in text or text.startswith("u"):
        return 1.0
    return _LENGTH_UM.get(text)


def read_pixel_size_um(path: str | Path) -> float | None:
    """Micrometres per pixel an image file records: its OME-XML ``PhysicalSizeX``, ImageJ's
    ``unit=`` with ``XResolution``, or ``XResolution`` per centimetre; else None (inch dpi
    is an editor's placeholder)."""
    try:
        with Image.open(path) as handle:
            tags: dict[int, object] = dict(getattr(handle, "tag_v2", None) or {})
    except IMAGE_FAILURES:
        return None
    held = tags.get(270)
    text = held if isinstance(held, str) else ""
    value = re.search(r'PhysicalSizeX="([-+0-9.eE]+)"', text)
    unit = re.search(r'PhysicalSizeXUnit="([^"]*)"', text)
    factor = _unit_um(unit.group(1) if unit else "")
    if value is not None and factor is not None and float(value.group(1)) * factor > 0:
        return float(value.group(1)) * factor
    code = tags.get(296)
    per_unit_um = 1e4 if isinstance(code, numbers.Integral) and int(code) == 3 else None
    named = re.search(r"^unit=(.+)$", text, re.MULTILINE) if text.startswith("ImageJ=") else None
    if named is not None and named.group(1).strip():
        per_unit_um = _unit_um(named.group(1))
    resolution = tags.get(282)
    if per_unit_um is None or not isinstance(resolution, numbers.Real):
        return None
    return per_unit_um / float(resolution) if float(resolution) > 0 else None


@dataclass(frozen=True)
class TiffSeries:
    """A TIFF's first series, read a pyramid level or a window at a time: one grey or colour
    image (``YX``, ``YXS``) or one plane per page (``CYX``); *shapes* its levels', full first."""

    axes: Literal["YX", "YXS", "CYX"]
    dtype: np.dtype[np.generic]
    shapes: tuple[tuple[int, ...], ...]
    pages: int

    def level_size(self, level: int) -> tuple[int, int]:
        shape = self.shapes[level]
        return (shape[2], shape[1]) if self.axes == "CYX" else (shape[1], shape[0])

    @property
    def size(self) -> tuple[int, int]:
        return self.level_size(0)

    def working_level(self, min_edge: int) -> int:
        """The smallest level whose long side is at least *min_edge* (else the full one)."""
        levels = range(1, len(self.shapes))
        return max((at for at in levels if max(self.level_size(at)) >= min_edge), default=0)

    @property
    def plain(self) -> bool:
        """One 8- or 16-bit grey or colour image: its working copy is read from a level."""
        if self.axes == "CYX" or self.dtype not in PLAIN_DTYPES:
            return False
        return self.axes == "YX" or self.shapes[0][-1] in (3, 4)

    @property
    def planes_pyramid(self) -> bool:
        """One plane per page with a pyramid: its working copy is read from a level."""
        return self.axes == "CYX" and self.pages > 1 and len(self.shapes) > 1


@dataclass(frozen=True)
class WholeFile:
    """Any other image file, decoded whole: a PNG, a JPEG, a TIFF whose series is not cut."""

    size: tuple[int, int]
    pages: int


SectionFile = TiffSeries | WholeFile


@functools.lru_cache(maxsize=1024)
def _described(path: Path, _stamp: tuple[int, int]) -> SectionFile:
    pages = 1
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as handle:
            pages = len(handle.pages)
            if handle.series:
                series = handle.series[0]
                shapes = tuple(tuple(int(n) for n in level.shape) for level in series.levels)
                dtype = np.dtype(series.dtype)
                match axes := str(series.axes):
                    case "YX" | "YXS":
                        return TiffSeries(axes, dtype, shapes, pages)
                    case _ if len(axes) == 3 and axes.endswith("YX") and shapes[0][0] == pages > 1:
                        return TiffSeries("CYX", dtype, shapes, pages)
                    case _:
                        x, y = series.shape[axes.index("X")], series.shape[axes.index("Y")]
                        return WholeFile((int(x), int(y)), max(1, pages))
    with Image.open(path) as image:
        return WholeFile((int(image.size[0]), int(image.size[1])), max(1, pages))


def section_file(path: str | Path) -> SectionFile:
    """What *path* holds, from its header (kept while the file's size and time stay)."""
    held = Path(path)
    info = held.stat()
    return _described(held, (info.st_size, info.st_mtime_ns))


def file_size(path: str | Path) -> tuple[int, int]:
    """The image file's full-resolution ``(width, height)``, from its header."""
    return section_file(path).size


def page_count(path: str | Path) -> int:
    """How many pages :func:`read_pages` returns, from the header."""
    return section_file(path).pages


def _level_array(path: str | Path, level: int) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(path) as handle:
        return np.asarray(handle.series[0].levels[level].asarray())


def read_pages(path: str | Path) -> list[np.ndarray]:
    """Every page of an image file, in its sample type: each of a multi-page TIFF, else one."""
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as handle:
            pages = [np.asarray(page.asarray()) for page in handle.pages]
        if pages:
            return pages
    with Image.open(path) as handle:
        return [np.asarray(handle)]


def _working_page(path: str | Path, min_edge: int, max_edge: int) -> np.ndarray:
    """A plain TIFF's working level, else the first page as PIL decodes it (a JPEG at the
    draft scale nearest *max_edge*; a mode with no array of its own made RGB)."""
    found = section_file(path)
    if isinstance(found, TiffSeries) and found.plain:
        return _level_array(path, found.working_level(min_edge))
    with Image.open(path) as handle:
        if handle.format == "JPEG":
            handle.draft("RGB", (max_edge, max_edge))
        if handle.mode in ("L", "RGB", *WIDE_MODES):
            return np.asarray(handle)
        return np.asarray(handle.convert("RGB"))


def _stretched(values: np.ndarray) -> np.ndarray:
    """*values* as 8 bits from their own range, in float32 bands (zeros where none)."""
    out = np.zeros(values.shape, dtype=np.uint8)
    if not values.size:
        return out
    lo = float(np.asarray(values.min()).astype(np.float32))
    hi = float(np.asarray(values.max()).astype(np.float32))
    if not hi > lo:
        return out
    rows = max(1, STRETCH_BAND_VALUES // max(1, values[0].size))
    for top in range(0, values.shape[0], rows):
        band = values[top : top + rows].astype(np.float32)
        band -= lo
        band /= hi - lo
        band *= 255.0
        out[top : top + rows] = band.astype(np.uint8)
    return out


def _page_picture(page: np.ndarray) -> Image.Image:
    """One page as an 8-bit grey or RGB image (RGBA made RGB)."""
    array = np.asarray(page)
    if array.dtype == np.bool_:
        array = array.astype(np.uint8) * 255
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (3, 4)):
        raise ValueError(f"Unsupported page shape {array.shape}")
    picture = Image.fromarray(array if array.dtype == np.uint8 else _stretched(array))
    return picture if picture.mode in ("L", "RGB") else picture.convert("RGB")


def within_edge(size: tuple[int, int], max_edge: int = WORKING_MAX_EDGE) -> tuple[int, int]:
    """*size* scaled down, aspect kept, to at most *max_edge* on its long side."""
    if max(size) <= max_edge:
        return size
    scale = max_edge / float(max(size))
    return (max(1, round(size[0] * scale)), max(1, round(size[1] * scale)))


def _shrunk(image: Image.Image, max_edge: int | None) -> Image.Image:
    if max_edge is None or max(image.size) <= max_edge:
        return image
    return image.resize(
        within_edge(image.size, max_edge), Image.Resampling.LANCZOS, reducing_gap=3.0
    )


def _working_rgb(page: np.ndarray, max_edge: int) -> Image.Image:
    """*page* as 8-bit RGB at most *max_edge* long, shrunk before a grey page is made RGB."""
    shrunk = _shrunk(_page_picture(page), max_edge)
    return shrunk if shrunk.mode == "RGB" else shrunk.convert("RGB")


def _page_channel(page: np.ndarray, max_edge: int | None) -> np.ndarray:
    """One page as one 8-bit channel at most *max_edge* long (a colour page its luminance)."""
    picture = _page_picture(page)
    return np.asarray(_shrunk(picture.convert("L"), max_edge), dtype=np.uint8)


def read_working_image(
    path: str | Path, min_edge: int = WORKING_MIN_EDGE, max_edge: int = WORKING_MAX_EDGE
) -> tuple[Image.Image, float]:
    """``(8-bit RGB image, file pixels per image pixel)`` of a file's first image, a plain TIFF
    read at its smallest level at least *min_edge* long, shrunk to *max_edge*."""
    image = _working_rgb(_working_page(path, min_edge, max_edge), max_edge)
    return image, section_file(path).size[0] / float(image.width)


def working_size(
    path: str | Path, *, min_edge: int = WORKING_MIN_EDGE, max_edge: int = WORKING_MAX_EDGE
) -> tuple[tuple[int, int], float]:
    """``((width, height), file pixels per pixel)`` of :func:`read_working_image`, from the
    header."""
    found = section_file(path)
    if isinstance(found, TiffSeries) and found.plain:
        size = found.level_size(found.working_level(min_edge))
    else:
        with Image.open(path) as handle:
            if handle.format == "JPEG":
                handle.draft("RGB", (max_edge, max_edge))
            size = (int(handle.size[0]), int(handle.size[1]))
    size = within_edge(size, max_edge)
    return size, found.size[0] / float(size[0])


class IntensityRange(NamedTuple):
    """The file intensities a page's working planes map to 0 and to 255."""

    low: float
    high: float


def _range(page: np.ndarray) -> IntensityRange:
    """The stretch :func:`_page_picture` gives *page*: none for 8 bits, else its own range."""
    if page.dtype == np.bool_ or page.dtype == np.uint8:
        return IntensityRange(0.0, 255.0)
    low, high = float(page.min()), float(page.max())
    return IntensityRange(low, high if high > low else low + 1.0)


@dataclass(frozen=True)
class WorkingCopy:
    """A section's raw channels at working size: 8-bit planes, each one's intensity range,
    and file pixels per plane pixel."""

    names: tuple[str, ...]
    planes: list[np.ndarray]
    ranges: dict[str, IntensityRange]
    factor: float


def working_copy(
    path: str | Path,
    names: tuple[str, ...] | None = None,
    min_edge: int = WORKING_MIN_EDGE,
    max_edge: int = WORKING_MAX_EDGE,
) -> WorkingCopy:
    """A section file's raw channels: one page is red, green and blue (``gray`` when the three
    are equal); several pages are a plane each, named *names* when one per page, else ``ch1``,
    ``ch2``..."""
    found = section_file(path)
    if found.pages <= 1:
        page = _working_page(path, min_edge, max_edge)
        image = _working_rgb(page, max_edge)
        rgb = np.asarray(image, dtype=np.uint8)
        planes = [np.ascontiguousarray(rgb[..., index]) for index in range(3)]
        factor = found.size[0] / float(image.width)
        if np.array_equal(planes[0], planes[1]) and np.array_equal(planes[1], planes[2]):
            return WorkingCopy(("gray",), planes[:1], {"gray": _range(page)}, factor)
        ranges: dict[str, IntensityRange] = dict.fromkeys(RGB_CHANNEL_NAMES, _range(page))
        return WorkingCopy(RGB_CHANNEL_NAMES, planes, ranges, factor)
    if isinstance(found, TiffSeries) and found.planes_pyramid:
        pages = list(_level_array(path, found.working_level(min_edge)))
        planes = [_page_channel(page, None) for page in pages]
    else:
        pages = read_pages(path)
        planes = [_page_channel(page, max_edge) for page in pages]
    if names is None or len(names) != len(planes):
        names = tuple(f"ch{index + 1}" for index in range(len(planes)))
    ranges = {name: _range(page) for name, page in zip(names, pages, strict=True)}
    return WorkingCopy(names, planes, ranges, found.size[0] / float(planes[0].shape[1]))


def mask_box(
    size: tuple[int, int], mask: np.ndarray, *, margin: float = FRAME_MARGIN
) -> tuple[int, int, int, int] | None:
    """The bounding box of *mask* (scaled onto *size*) plus *margin*; None when empty or
    degenerate."""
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
    return None if box[2] - box[0] < 2 or box[3] - box[1] < 2 else box


def prepared_size(size: tuple[int, int], *, max_long_edge: int) -> tuple[int, int]:
    """*size* shrunk, aspect kept, to at most :data:`MAX_RENDER_PIXELS` and *max_long_edge*."""
    width, height = int(size[0]), int(size[1])
    scale = min(
        1.0,
        math.sqrt(min(1.0, MAX_RENDER_PIXELS / float(width * height))),
        max_long_edge / float(max(width, height)),
    )
    if scale >= 0.999999:
        return width, height
    return max(1, int(math.floor(width * scale))), max(1, int(math.floor(height * scale)))
