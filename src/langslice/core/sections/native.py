"""Sections at their image file's own resolution, a window at a time: what a zoom shows."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import orientation_fractions, pixel_fraction_map, turned
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.pictures.frame import Frame, Rendered, section_view
from langslice.core.sections.images import (
    PREPROCESSED,
    Channels,
    FileColours,
    OneImage,
    SectionLook,
    colour_file,
    entry_of,
    raw_plane,
)
from langslice.core.sections.reading import IntensityRange, TiffSeries, read_pages, section_file
from langslice.core.sections.slides import OriginalScene, as_stored, held_slide
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)

READ_MARGIN = 1
MAX_READ_PIXELS = 48_000_000
LUMINANCE = (0.299, 0.587, 0.114)
_UNTURN = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


@dataclass(frozen=True)
class Region:
    """A window of an image file as read, in the file's sample type: read pixel ``(j, i)`` is
    level pixel ``origin + (j, i) * stride``, a level pixel spanning ``downsample`` file pixels."""

    pages: list[np.ndarray]
    file_size: tuple[int, int]
    origin: tuple[int, int]
    stride: int
    downsample: float

    def to_read(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """File pixel coordinates (centres at integers) as read-array coordinates."""
        d = self.downsample
        rx = ((np.asarray(x) + 0.5) / d - 0.5 - self.origin[0]) / self.stride
        ry = ((np.asarray(y) + 0.5) / d - 0.5 - self.origin[1]) / self.stride
        return rx, ry


def _clamped(box: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, x1 = max(0, min(x0, width - 1)), max(1, min(x1, width))
    y0, y1 = max(0, min(y0, height - 1)), max(1, min(y1, height))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _stride(pixels: int, step: int) -> int:
    """Half *step*, more while reading *pixels* would pass :data:`MAX_READ_PIXELS`."""
    stride = max(1, step // 2)
    while pixels / float(stride * stride) > MAX_READ_PIXELS:
        stride += 1
    return stride


def read_region(path: str | Path, box: tuple[int, int, int, int], step: int = 1) -> Region:
    """The file pixels in *box* ``(x0, y0, x1, y1)``, one read pixel per about *step*: a TIFF's
    tiles or strips from its coarsest level still that fine, any other file decoded whole."""
    step = max(1, int(step))
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        try:
            found = _read_tiff_region(path, box, step)
        except IMAGE_FAILURES as exc:
            logger.debug("windowed read of %s failed (%s); decoding it whole", path, exc)
            found = None
        if found is not None:
            return found
    pages = read_pages(path)
    height, width = pages[0].shape[:2]
    x0, y0, x1, y1 = _clamped(box, (width, height))
    stride = _stride((x1 - x0) * (y1 - y0) * len(pages), step)
    return Region(
        [page[y0:y1:stride, x0:x1:stride] for page in pages], (width, height), (x0, y0), stride, 1.0
    )


def read_original(original: OriginalScene, box: tuple[int, int, int, int], step: int = 1) -> Region:
    """:func:`read_region` of a working copy's slide, area averaged by the largest power of two
    at most *step* (as a pyramid level is), a strip of rows at a time."""
    step = max(1, int(step))
    down = 1 << (step.bit_length() - 1)
    x0, y0, x1, y1 = _clamped(box, original.size)
    x0, y0 = x0 // down * down, y0 // down * down
    cols, rows = math.ceil((x1 - x0) / down), math.ceil((y1 - y0) / down)
    with held_slide(original) as (reader, scene):
        planes = 1 if scene.rgb else max(1, len(scene.channels))
        stride = _stride(cols * rows * planes, max(1, step // down))
        strip = max(down, MAX_READ_PIXELS // max(1, x1 - x0) // down * down)
        pages: list[np.ndarray] = []
        for plane in range(planes):
            parts: list[np.ndarray] = []
            for top in range(y0, y1, strip):
                bottom = min(y1, top + strip)
                part = as_stored(reader.window(scene, plane, (x0, top, x1, bottom)))
                if down > 1:
                    size = (math.ceil((x1 - x0) / down), math.ceil((bottom - top) / down))
                    part = np.asarray(cv2.resize(part, size, interpolation=cv2.INTER_AREA))
                parts.append(part)
            pages.append(np.concatenate(parts)[::stride, ::stride])
    return Region(pages, original.size, (x0 // down, y0 // down), stride, float(down))


def section_region(
    ws: Workspace, slice_id: str, box: tuple[int, int, int, int], step: int = 1
) -> Region:
    """:func:`read_region` of a section: from its slide when its file is a working copy."""
    original = ws.originals.get(slice_id)
    if original is not None:
        return read_original(original, box, step)
    return read_region(ws.image_path(slice_id), box, step)


def windowed(path: str | Path) -> bool:
    """Whether :func:`read_region` reads *path* a window at a time, not decoding it whole."""
    try:
        return isinstance(section_file(path), TiffSeries)
    except IMAGE_FAILURES:
        return False


def _read_tiff_region(path: str | Path, box: tuple[int, int, int, int], step: int) -> Region | None:
    import tifffile
    import zarr

    found = section_file(path)
    if not isinstance(found, TiffSeries):
        return None
    full = found.size
    chosen, downsample = 0, 1.0
    for index in range(len(found.shapes)):
        ratio = full[0] / float(found.level_size(index)[0])
        if ratio <= step + 1e-6 and ratio >= downsample:
            chosen, downsample = index, ratio
    x0, y0, x1, y1 = _clamped(box, full)
    lx0, ly0 = int(math.floor(x0 / downsample)), int(math.floor(y0 / downsample))
    lx1, ly1 = int(math.ceil(x1 / downsample)), int(math.ceil(y1 / downsample))
    many = found.axes == "CYX"
    planes = found.pages if many else 1
    stride = _stride((lx1 - lx0) * (ly1 - ly0) * planes, max(1, int(step / downsample)))
    rows, cols = slice(ly0, ly1, stride), slice(lx0, lx1, stride)
    with tifffile.TiffFile(path) as handle:
        store = handle.series[0].aszarr(level=chosen)
        try:
            array = zarr.open_array(store, mode="r")
            if many:
                pages = [np.asarray(plane) for plane in np.asarray(array[:, rows, cols])]
            else:
                pages = [np.asarray(array[rows, cols])]
        finally:
            store.close()
    return Region(pages, full, (lx0, ly0), stride, downsample)


def _mapped(page: np.ndarray, held: IntensityRange) -> np.ndarray:
    """A page's samples as its working planes hold them (0..255, float)."""
    if page.dtype == np.bool_:
        return page.astype(np.float32) * 255.0
    if page.dtype == np.uint8:
        return page.astype(np.float32)
    values = (page.astype(np.float32) - held.low) / max(held.high - held.low, 1e-12) * 255.0
    return np.clip(values, 0.0, 255.0)


def window_planes(
    pages: list[np.ndarray], names: tuple[str, ...], ranges: dict[str, IntensityRange]
) -> list[np.ndarray]:
    """The raw channels *names* of a window, ``0..1`` float32, stretched as the working planes."""
    if len(pages) == 1:
        page = np.asarray(pages[0])
        held = ranges[names[0]]
        if page.ndim == 2:
            return [_mapped(page, held) / 255.0]
        rgb = _mapped(page[..., :3], held) / 255.0
        return [rgb[..., 0]] if names == ("gray",) else [rgb[..., index] for index in range(3)]
    planes: list[np.ndarray] = []
    for page, name in zip(pages, names, strict=False):
        mapped = _mapped(page if page.ndim == 2 else page[..., :3], ranges[name]) / 255.0
        if mapped.ndim == 3:
            mapped = mapped @ np.array(LUMINANCE, dtype=np.float32)
        planes.append(mapped.astype(np.float32))
    return planes


@dataclass(frozen=True)
class ChannelLook:
    """A look as a sum over the raw channels, so the file's own pixels can be drawn in it:
    channel ``i`` (0 to 255) stretched from ``low[i]`` to ``high[i]`` and added in
    ``colour[i]`` (RGB, 0 to 255), the sum clipped to 255."""

    low: np.ndarray
    high: np.ndarray
    colour: np.ndarray

    def rgb(self, values: np.ndarray) -> np.ndarray:
        """``(..., 3)`` uint8 of *values* ``(..., k)``, the raw channels 0..1."""
        stretched = np.clip((values * 255.0 - self.low) / (self.high - self.low), 0.0, 1.0)
        return (np.clip(stretched @ self.colour, 0.0, 255.0) + 0.5).astype(np.uint8)


def channel_look(ws: Workspace, record: SectionRecord, look: SectionLook) -> ChannelLook | None:
    """*look* as a :class:`ChannelLook`; None for an older folder's made image, which exists at
    the working copy's size only."""
    from langslice.core.sections.channels import auto_limits, channel_colors

    names = list(ws.channel_names(record.id))
    low = np.zeros(len(names), dtype=np.float32)
    high = np.full(len(names), 255.0, dtype=np.float32)
    colour = np.zeros((len(names), 3), dtype=np.float32)
    coloured = colour_file(ws, record.id)
    match look:
        case Channels(names=shown):
            planes = [raw_plane(ws, record.id, name).astype(np.float32) for name in shown]
            for (name, _word, rgb), (lo, hi) in zip(
                channel_colors(shown), auto_limits(planes), strict=True
            ):
                index = names.index(name)
                low[index], high[index] = lo, hi if hi > lo else lo + 1.0
                colour[index] += np.asarray(rgb, dtype=np.float32)
        case OneImage(name=name) if name in names:
            colour[names.index(name)] = 255.0
        case OneImage(name=name) if name != PREPROCESSED or entry_of(record, name) is not None:
            return None
        case FileColours() if coloured:
            colour[...] = np.eye(3) * 255.0
        case OneImage() if coloured:
            colour[...] = np.asarray(LUMINANCE, dtype=np.float32)[:, None] * 255.0
        case _:
            colour[0] = 255.0
    return ChannelLook(low, high, colour)


def working_look(ws: Workspace, record: SectionRecord, look: SectionLook) -> np.ndarray:
    """The section in *look* on its unturned working copy: ``(rows, cols, 3)``, 0..1."""
    from langslice.core.sections.renders import render_slice

    size, _factor = ws.working_size(record.id)
    flat = render_slice(ws, record, long_edge=max(size), look=look)
    if record.flip:
        flat = flat.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    turn = _UNTURN.get(int(record.rotation_deg) % 360)
    flat = (flat if turn is None else flat.transpose(turn)).convert("RGB")
    if flat.size != size:
        flat = flat.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(flat, dtype=np.float32) / 255.0


@dataclass(frozen=True)
class NativePixels:
    """The RGB pixels asked for, those on the image, and the picture pixels one file pixel spans."""

    rgb: np.ndarray
    inside: np.ndarray
    enlarged: float


def section_pixels(
    ws: Workspace,
    record: SectionRecord,
    look: SectionLook,
    x: np.ndarray,
    y: np.ndarray,
    *,
    shown: ChannelLook | None = None,
) -> NativePixels:
    """The section in *look* at unturned working-copy points ``(x, y)`` (pixel centres at
    integers), read from the file at its own resolution (*shown*: its :func:`channel_look`
    when the caller holds it); a made image is enlarged from the working copy."""
    (width, height), _factor = ws.working_size(record.id)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    inside = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)
    if not inside.any():
        return NativePixels(np.zeros((*x.shape, 3), dtype=np.uint8), inside, 1.0)
    file_w, file_h = ws.file_size(record.id)
    fx, fy = file_w / float(width), file_h / float(height)
    px, py = (x + 0.5) * fx - 0.5, (y + 0.5) * fy - 0.5
    spacing = _spacing(px, py, inside)
    enlarged = 1.0 / max(spacing, 1e-9)
    shown = shown if shown is not None else channel_look(ws, record, look)
    if shown is None:
        drawn = cv2.remap(
            working_look(ws, record, look),
            x.astype(np.float32),
            y.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rgb = (np.clip(drawn, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return NativePixels(rgb, inside, enlarged)
    xs, ys = np.extract(inside, x), np.extract(inside, y)
    bx0 = max(0, int(math.floor(float(xs.min()))) - READ_MARGIN)
    by0 = max(0, int(math.floor(float(ys.min()))) - READ_MARGIN)
    bx1 = min(width, int(math.ceil(float(xs.max()))) + READ_MARGIN + 1)
    by1 = min(height, int(math.ceil(float(ys.max()))) + READ_MARGIN + 1)
    box = (
        int(math.floor(bx0 * fx)) - 2,
        int(math.floor(by0 * fy)) - 2,
        int(math.ceil(bx1 * fx)) + 2,
        int(math.ceil(by1 * fy)) + 2,
    )
    region = section_region(ws, record.id, box, max(1, int(math.floor(spacing))))
    names = tuple(ws.channel_names(record.id))
    raw = window_planes(region.pages, names, ws.intensity_ranges(record.id))
    rx, ry = region.to_read(px, py)
    shrink = spacing / (region.downsample * region.stride)
    if shrink > 1.5:
        rows, cols = raw[0].shape[:2]
        size = (max(1, round(cols / shrink)), max(1, round(rows / shrink)))
        raw = [cv2.resize(plane, size, interpolation=cv2.INTER_AREA) for plane in raw]
        rx = (rx + 0.5) * size[0] / float(cols) - 0.5
        ry = (ry + 0.5) * size[1] / float(rows) - 0.5
    mx, my = rx.astype(np.float32), ry.astype(np.float32)
    fine = np.stack(
        [
            cv2.remap(
                np.ascontiguousarray(plane, dtype=np.float32),
                mx,
                my,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            for plane in raw
        ],
        axis=-1,
    )
    return NativePixels(shown.rgb(fine), inside, enlarged)


def framed_window(
    ws: Workspace,
    record: SectionRecord,
    look: SectionLook,
    window: tuple[float, ...],
    long_edge: int,
) -> tuple[Rendered, float]:
    """``(picture, enlarged)`` of *window* ``[x0, y0, x1, y1]`` (fractions of the section's
    whole picture, turned and flipped as shown) read from the file in *look*, *long_edge* long."""
    (width, height), _factor = ws.working_size(record.id)
    x0, y0, x1, y1 = (float(v) for v in window)
    to_file = AffineTransform(
        np.linalg.inv(orientation_fractions(record.rotation_deg, flip=record.flip))
    )
    corners = to_file.transform_points([[x0, y0], [x1, y1]])
    file_w, file_h = ws.file_size(record.id)
    native_w = abs(corners[1, 0] - corners[0, 0]) * file_w
    native_h = abs(corners[1, 1] - corners[0, 1]) * file_h
    if int(record.rotation_deg) % 180:
        native_w, native_h = native_h, native_w
    scale = long_edge / max(native_w, native_h, 1e-9)
    cols, rows = max(1, round(native_w * scale)), max(1, round(native_h * scale))
    fx = x0 + (np.arange(cols, dtype=np.float64) + 0.5) / cols * (x1 - x0)
    fy = y0 + (np.arange(rows, dtype=np.float64) + 0.5) / rows * (y1 - y0)
    grid_x, grid_y = np.meshgrid(fx, fy)
    on_file = to_file.transform_points(np.stack([grid_x, grid_y], axis=-1))
    found = section_pixels(
        ws, record, look, on_file[..., 0] * width - 0.5, on_file[..., 1] * height - 0.5
    )
    render = turned((width, height), record.rotation_deg)
    to_render = np.array(
        [[render[0], 0.0, -0.5], [0.0, render[1], -0.5], [0.0, 0.0, 1.0]]
    ) @ pixel_fraction_map((cols, rows), (x0, y0, x1, y1))
    view = section_view(
        record.id, record.rotation_deg, record.flip, (cols, rows), to_render, render
    )
    return Rendered(Image.fromarray(found.rgb), Frame((cols, rows), section=view)), found.enlarged


def _spacing(px: np.ndarray, py: np.ndarray, inside: np.ndarray) -> float:
    """File pixels between neighbouring picture pixels (the median along both picture axes)."""
    steps: list[np.ndarray] = []
    if px.shape[1] > 1:
        keep = inside[:, 1:] & inside[:, :-1]
        steps.append(np.hypot(np.diff(px, axis=1), np.diff(py, axis=1))[keep])
    if px.shape[0] > 1:
        keep = inside[1:, :] & inside[:-1, :]
        steps.append(np.hypot(np.diff(px, axis=0), np.diff(py, axis=0))[keep])
    joined = np.concatenate(steps) if steps else np.array([1.0])
    return float(np.median(joined)) if joined.size else 1.0
