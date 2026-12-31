"""Sections at their image file's own resolution, a window at a time: what a zoom shows."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import orientation_fractions, pixel_fraction_map, turned
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.pictures.frame import Frame, Rendered, section_view
from langslice.core.sections.images import (
    OPENING_SOURCE,
    PREPROCESSED,
    SectionLook,
    entry_of,
    raw_plane,
)
from langslice.core.sections.reading import (
    RGB_CHANNEL_NAMES,
    IntensityRange,
    page_count,
    read_pages,
)
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)

READ_MARGIN = 1
MAX_READ_PIXELS = 48_000_000

_ROTATIONS = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


def unorient(image: Image.Image, rotation_deg: int, flip: bool) -> Image.Image:
    """*image* (a render turned then flipped) as it was before both."""
    if flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    turn = _ROTATIONS.get(int(rotation_deg) % 360)
    return image.transpose(turn) if turn is not None else image


@dataclass(frozen=True)
class Region:
    """A window of an image file as read: its pages (the file's own sample type) and where they sit.

    Read pixel ``(j, i)`` is level pixel ``origin + (j, i) * stride``, a level
    pixel spanning ``downsample`` file pixels.
    """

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


def read_region(path: str | Path, box: tuple[int, int, int, int], step: int = 1) -> Region:
    """The file pixels in *box* ``(x0, y0, x1, y1)``, one read pixel per about *step* file pixels.

    A TIFF decodes only the tiles or strips the box touches, from the coarsest
    pyramid level still that fine; any other file is decoded whole and cut.
    """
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
        pages=[page[y0:y1:stride, x0:x1:stride] for page in pages],
        file_size=(width, height),
        origin=(x0, y0),
        stride=stride,
        downsample=1.0,
    )


def _clamped(box: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, x1 = max(0, min(x0, width - 1)), max(1, min(x1, width))
    y0, y1 = max(0, min(y0, height - 1)), max(1, min(y1, height))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _stride(pixels: int, step: int) -> int:
    """A stride for reading *pixels* at *step*: half the step, more when the read is too big."""
    stride = max(1, step // 2)
    while pixels / float(stride * stride) > MAX_READ_PIXELS:
        stride += 1
    return stride


def _paged(handle: Any) -> bool | None:
    """How :func:`read_region` cuts an open TIFF's first series: True for one plane per page,
    False for one page (grey or colour), None when it cannot cut it and decodes it whole."""
    if not handle.series:
        return None
    series = handle.series[0]
    axes = series.axes
    count = len(handle.pages)
    if axes in ("YX", "YXS"):
        return False
    if len(axes) == 3 and axes.endswith("YX") and count > 1 and series.shape[0] == count:
        return True
    return None


def windowed(path: str | Path) -> bool:
    """Whether :func:`read_region` reads *path* a window at a time (a TIFF whose first series
    it can cut, strips or tiles, at any pyramid level) rather than decoding it whole."""
    if Path(path).suffix.lower() not in (".tif", ".tiff"):
        return False
    import tifffile

    try:
        with tifffile.TiffFile(path) as handle:
            return _paged(handle) is not None
    except IMAGE_FAILURES:
        return False


def _read_tiff_region(
    path: str | Path,
    box: tuple[int, int, int, int],
    step: int,
) -> Region | None:
    import tifffile
    import zarr

    with tifffile.TiffFile(path) as handle:
        many = _paged(handle)
        if many is None:
            return None
        series = handle.series[0]
        axes = series.axes
        count = len(handle.pages)
        levels = list(series.levels)
        full = (int(series.shape[axes.index("X")]), int(series.shape[axes.index("Y")]))
        chosen, downsample = 0, 1.0
        for index, level in enumerate(levels):
            ratio = full[0] / float(level.shape[axes.index("X")])
            if ratio <= step + 1e-6 and ratio >= downsample:
                chosen, downsample = index, ratio
        x0, y0, x1, y1 = _clamped(box, full)
        lx0, ly0 = int(math.floor(x0 / downsample)), int(math.floor(y0 / downsample))
        lx1, ly1 = int(math.ceil(x1 / downsample)), int(math.ceil(y1 / downsample))
        rest = max(1, int(step / downsample))
        stride = _stride((lx1 - lx0) * (ly1 - ly0) * (count if many else 1), rest)
        store = series.aszarr(level=chosen)
        try:
            array: Any = zarr.open(store, mode="r")
            rows, cols = slice(ly0, ly1, stride), slice(lx0, lx1, stride)
            if many:
                data = np.asarray(array[:, rows, cols])
                pages = [np.asarray(plane) for plane in data]
            elif axes == "YXS":
                pages = [np.asarray(array[rows, cols, :])]
            else:
                pages = [np.asarray(array[rows, cols])]
        finally:
            store.close()
    return Region(
        pages=pages, file_size=full, origin=(lx0, ly0), stride=stride, downsample=downsample
    )


def _mapped(page: np.ndarray, held: IntensityRange) -> np.ndarray:
    """A page's samples as its working planes hold them (0..255, float)."""
    if page.dtype == np.bool_:
        return page.astype(np.float32) * 255.0
    if page.dtype == np.uint8:
        return page.astype(np.float32)
    values = (page.astype(np.float32) - held.low) / max(held.high - held.low, 1e-12) * 255.0
    return np.clip(values, 0.0, 255.0)


def window_planes(
    pages: list[np.ndarray],
    names: tuple[str, ...],
    ranges: dict[str, IntensityRange],
) -> list[np.ndarray]:
    """The raw channels *names* of a window, ``0..1`` float32, stretched as the working planes."""
    if len(pages) == 1:
        page = np.asarray(pages[0])
        held = ranges[names[0]]
        if page.ndim == 2:
            return [_mapped(page, held) / 255.0]
        rgb = _mapped(page[..., :3], held) / 255.0
        if names == ("gray",):
            return [rgb[..., 0]]
        return [rgb[..., index] for index in range(3)]
    planes: list[np.ndarray] = []
    for page, name in zip(pages, names, strict=False):
        page = np.asarray(page)
        mapped = _mapped(page if page.ndim == 2 else page[..., :3], ranges[name]) / 255.0
        if mapped.ndim == 3:
            mapped = mapped @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        planes.append(mapped.astype(np.float32))
    return planes


LUMINANCE = (0.299, 0.587, 0.114)
"""The weights of red, green and blue in a colour page's grey (PIL's ``L``), the opening image."""


@dataclass(frozen=True)
class ChannelLook:
    """A look as a sum over the section's raw channels, so the image file's own pixels can be
    drawn in it: channel ``i`` (a working-plane value, 0 to 255) stretched from ``low[i]`` to
    ``high[i]`` and added in ``colour[i]`` (RGB, 0 to 255), the sum clipped to 255."""

    low: np.ndarray
    high: np.ndarray
    colour: np.ndarray

    def rgb(self, values: np.ndarray) -> np.ndarray:
        """``(..., 3)`` uint8 of *values* ``(..., k)``, the raw channels 0..1."""
        stretched = np.clip((values * 255.0 - self.low) / (self.high - self.low), 0.0, 1.0)
        return (np.clip(stretched @ self.colour, 0.0, 255.0) + 0.5).astype(np.uint8)


def channel_look(ws: Workspace, record: SectionRecord, look: SectionLook) -> ChannelLook | None:
    """*look* of *record* as a :class:`ChannelLook`: a raw channel, raw channels in their colours,
    the file's own colours or the opening ``preprocessed`` image; None for a made image, which
    exists at the working copy's size only."""
    from langslice.core.sections.channels import auto_limits, channel_colors

    names = [str(name) for name in ws.channel_names(record.id)]
    count = len(names)
    low = np.zeros(count, dtype=np.float32)
    high = np.full(count, 255.0, dtype=np.float32)
    colour = np.zeros((count, 3), dtype=np.float32)
    coloured = tuple(names) == RGB_CHANNEL_NAMES and page_count(ws.image_path(record.id)) == 1
    if look is not None and look.get("file"):
        if coloured:
            colour[...] = np.eye(3) * 255.0
        else:
            colour[0] = 255.0
        return ChannelLook(low, high, colour)
    if look is not None and "overlay" in look:
        shown = [str(name) for name in look["overlay"]]
        planes = [raw_plane(ws, record.id, name).astype(np.float32) for name in shown]
        for (name, _word, rgb), (lo, hi) in zip(
            channel_colors(shown), auto_limits(planes), strict=True
        ):
            index = names.index(name)
            low[index], high[index] = lo, hi if hi > lo else lo + 1.0
            colour[index] += np.asarray(rgb, dtype=np.float32)
        return ChannelLook(low, high, colour)
    name = PREPROCESSED if look is None else str(look.get("image"))
    if name in names:
        colour[names.index(name)] = 255.0
        return ChannelLook(low, high, colour)
    entry = entry_of(record, name)
    if name != PREPROCESSED or (entry is not None and dict(entry.source) != OPENING_SOURCE):
        return None
    if coloured:
        colour[...] = np.asarray(LUMINANCE, dtype=np.float32)[:, None] * 255.0
    else:
        colour[0] = 255.0
    return ChannelLook(low, high, colour)


def working_look(ws: Workspace, record: SectionRecord, look: SectionLook) -> np.ndarray:
    """The section in *look* on its unturned working copy: ``(rows, cols, 3)``, 0..1."""
    from langslice.core.sections.renders import render_slice

    size, _factor = ws.working_size(record.id)
    drawn = render_slice(ws, record, long_edge=max(size), look=look)
    flat = unorient(drawn, record.rotation_deg, record.flip).convert("RGB")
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
    """The section's pixels at working-copy points ``(x, y)`` (arrays of the picture's shape).

    Points are on the working copy before turn and flip, pixel centres at
    integers; the pixels are read from the file at its own resolution, shown
    in *look* (*shown* its :func:`channel_look` when the caller holds it
    already). A made image has no pixels finer than its file, so it is
    enlarged from the working copy.
    """
    (width, height), _factor = ws.working_size(record.id)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    inside = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)
    if not inside.any():
        return NativePixels(np.zeros((*x.shape, 3), dtype=np.uint8), inside, 1.0)
    path = ws.image_path(record.id)
    file_w, file_h = file_size(path)
    fx, fy = file_w / float(width), file_h / float(height)
    px, py = (x + 0.5) * fx - 0.5, (y + 0.5) * fy - 0.5
    spacing = _spacing(px, py, inside)
    enlarged = 1.0 / max(spacing, 1e-9)
    if shown is None:
        shown = channel_look(ws, record, look)
    if shown is None:
        drawn = cv2.remap(
            working_look(ws, record, look),
            x.astype(np.float32),
            y.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rgb = (np.clip(drawn, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return NativePixels(rgb=rgb, inside=inside, enlarged=enlarged)
    from langslice.core.sections.channels import intensity_ranges

    bx0 = max(0, int(math.floor(x[inside].min())) - READ_MARGIN)
    by0 = max(0, int(math.floor(y[inside].min())) - READ_MARGIN)
    bx1 = min(width, int(math.ceil(x[inside].max())) + READ_MARGIN + 1)
    by1 = min(height, int(math.ceil(y[inside].max())) + READ_MARGIN + 1)
    box = (
        int(math.floor(bx0 * fx)) - 2,
        int(math.floor(by0 * fy)) - 2,
        int(math.ceil(bx1 * fx)) + 2,
        int(math.ceil(by1 * fy)) + 2,
    )
    region = read_region(path, box, max(1, int(math.floor(spacing))))
    names = tuple(ws.channel_names(record.id))
    raw = window_planes(region.pages, names, intensity_ranges(ws, record.id))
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
    return NativePixels(rgb=shown.rgb(fine), inside=inside, enlarged=enlarged)


def framed_window(
    ws: Workspace,
    record: SectionRecord,
    look: SectionLook,
    window: tuple[float, ...],
    long_edge: int,
) -> tuple[Rendered, float]:
    """``(picture, enlarged)`` of *window* read from the image file in *look*.

    *window* is ``[x0, y0, x1, y1]`` fractions of the section's whole picture,
    turned and flipped as shown; the picture's long side is *long_edge*.
    """
    (width, height), _factor = ws.working_size(record.id)
    x0, y0, x1, y1 = (float(v) for v in window)
    to_file = AffineTransform(
        np.linalg.inv(orientation_fractions(record.rotation_deg, record.flip))
    )
    corners = to_file.transform_points([[x0, y0], [x1, y1]])
    corners_x, corners_y = corners[:, 0], corners[:, 1]
    file_w, file_h = file_size(ws.image_path(record.id))
    native_w = abs(corners_x[1] - corners_x[0]) * file_w
    native_h = abs(corners_y[1] - corners_y[0]) * file_h
    if int(record.rotation_deg) % 180:
        native_w, native_h = native_h, native_w
    scale = long_edge / max(native_w, native_h, 1e-9)
    cols, rows = max(1, round(native_w * scale)), max(1, round(native_h * scale))
    fx = x0 + (np.arange(cols, dtype=np.float64) + 0.5) / cols * (x1 - x0)
    fy = y0 + (np.arange(rows, dtype=np.float64) + 0.5) / rows * (y1 - y0)
    grid_x, grid_y = np.meshgrid(fx, fy)
    on_file = to_file.transform_points(np.stack([grid_x, grid_y], axis=-1))
    ux, uy = on_file[..., 0], on_file[..., 1]
    found = section_pixels(ws, record, look, ux * width - 0.5, uy * height - 0.5)
    render = turned((width, height), record.rotation_deg)
    to_render = np.array(
        [[render[0], 0.0, -0.5], [0.0, render[1], -0.5], [0.0, 0.0, 1.0]]
    ) @ pixel_fraction_map((cols, rows), (x0, y0, x1, y1))
    image = Rendered(
        Image.fromarray(found.rgb),
        Frame(
            (cols, rows),
            section=section_view(
                record.id, record.rotation_deg, record.flip, (cols, rows), to_render, render
            ),
        ),
    )
    return image, found.enlarged


def file_size(path: str) -> tuple[int, int]:
    """The image file's full-resolution ``(width, height)``, from its header."""
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as handle:
            if handle.series:
                series = handle.series[0]
                return (
                    int(series.shape[series.axes.index("X")]),
                    int(series.shape[series.axes.index("Y")]),
                )
    with Image.open(path) as handle:
        return int(handle.size[0]), int(handle.size[1])


def _spacing(px: np.ndarray, py: np.ndarray, inside: np.ndarray) -> float:
    """File pixels between neighbouring picture pixels (the median, along both picture axes)."""
    steps: list[np.ndarray] = []
    if px.shape[1] > 1:
        keep = inside[:, 1:] & inside[:, :-1]
        steps.append(np.hypot(np.diff(px, axis=1), np.diff(py, axis=1))[keep])
    if px.shape[0] > 1:
        keep = inside[1:, :] & inside[:-1, :]
        steps.append(np.hypot(np.diff(px, axis=0), np.diff(py, axis=0))[keep])
    joined = np.concatenate(steps) if steps else np.array([1.0])
    return float(np.median(joined)) if joined.size else 1.0


__all__ = [
    "ChannelLook",
    "NativePixels",
    "Region",
    "channel_look",
    "file_size",
    "framed_window",
    "read_region",
    "section_pixels",
    "unorient",
    "window_planes",
    "windowed",
    "working_look",
]
