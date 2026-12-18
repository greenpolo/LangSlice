"""Sections at their image file's own resolution, a window at a time: what a zoom shows."""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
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
from langslice.core.sections.images import SectionLook
from langslice.core.sections.reading import IntensityRange, read_pages
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace
from langslice.runtime.machine import io_threads

logger = logging.getLogger(__name__)

FIT_RADIUS = 4
FIT_EPS = 1e-3
MARGIN = 3 * FIT_RADIUS
SOLVE_BAND_PIXELS = 1 << 14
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


def _box(image: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    return cv2.boxFilter(
        np.ascontiguousarray(image, dtype=np.float32),
        -1,
        (size, size),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def look_gain(target: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """``(k, 3)``: the one gain on *guide* (the k raw channels) that best gives *target*."""
    k = guide.shape[-1]
    g = guide.reshape(-1, k).astype(np.float64)
    t = target.reshape(-1, target.shape[-1]).astype(np.float64)
    g_mean, t_mean = g.mean(axis=0), t.mean(axis=0)
    cov_all = np.cov(g, rowvar=False).reshape(k, k) + 1e-6 * np.eye(k)
    cross_all = ((g - g_mean).T @ (t - t_mean)) / max(len(g) - 1, 1)
    return np.linalg.solve(cov_all, cross_all)


def _eliminated(matrix: np.ndarray, right: np.ndarray) -> np.ndarray:
    """:func:`solve_positive_definite` of one band of rows; numpy's own solve when a pivot of
    the band is not positive, so its matrices are not all positive definite."""
    k = matrix.shape[-1]
    upper = {(i, j): matrix[..., i, j].astype(np.float64) for i in range(k) for j in range(i, k)}
    rest = [right[..., i, :].astype(np.float64) for i in range(k)]
    for j in range(k):
        if not np.all(upper[j, j] > 0.0):
            return np.linalg.solve(matrix, right)
        for i in range(j + 1, k):
            factor = upper[j, i] / upper[j, j]
            for column in range(i, k):
                upper[i, column] -= factor * upper[j, column]
            rest[i] -= factor[..., None] * rest[j]
    found: list[np.ndarray] = []
    for i in reversed(range(k)):
        for column, known in zip(range(k - 1, i, -1), found, strict=True):
            rest[i] -= upper[i, column][..., None] * known
        found.append(rest[i] / upper[i, i][..., None])
    return np.stack(found[::-1], axis=-2).astype(np.float32)


def solve_positive_definite(matrix: np.ndarray, right: np.ndarray) -> np.ndarray:
    """``np.linalg.solve(matrix, right)`` where every pixel's *matrix* is symmetric positive
    definite: ``(rows, cols, k, k)`` and ``(rows, cols, k, d)`` float32 give ``(rows, cols, k, d)``
    float32.

    numpy solves float32 systems in float64 and rounds the answer, with one LAPACK call per
    pixel. This eliminates every pixel of a band of rows at once, in float64 too and without
    pivoting, which a positive definite matrix does not need. A band is about
    ``SOLVE_BAND_PIXELS`` pixels, whose planes a core's cache holds, and the bands are solved on
    the threads the machine opens images with. The two float64 answers agree to about 1e-14 of
    the largest, so the float32 values are numpy's, but for the few that lie that close to
    halfway between two float32 values: the next float32 then, mostly among values near zero.
    """
    rows, cols = matrix.shape[:2]
    step = max(1, SOLVE_BAND_PIXELS // max(cols, 1))
    bands = [slice(start, min(start + step, rows)) for start in range(0, rows, step)]

    def band(at: slice) -> np.ndarray:
        return _eliminated(matrix[at], right[at])

    threads = min(io_threads(), len(bands))
    if threads < 2:
        solved = [band(at) for at in bands]
    else:
        with ThreadPoolExecutor(threads, thread_name_prefix="look-fit") as pool:
            solved = list(pool.map(band, bands))
    if not solved:
        return np.empty(right.shape, dtype=np.float32)
    return np.concatenate(solved, axis=0)


def fit_look(
    target: np.ndarray,
    guide: np.ndarray,
    *,
    radius: int = FIT_RADIUS,
    eps: float = FIT_EPS,
    prior: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(offset (rows, cols, 3), gain (rows, cols, k, 3))`` of a colour guided filter.

    *target* (the look, ``0..1``) is fitted as an offset plus a gain on *guide*
    (the k raw channels), regularized towards *prior*, by default the gain fitted
    over the whole region (:func:`look_gain`), so a flat window keeps the
    region's contrast.
    """
    rows, cols, k = guide.shape
    if prior is None:
        prior = look_gain(target, guide)

    mean_g = np.stack([_box(guide[..., i], radius) for i in range(k)], axis=-1)
    mean_t = np.stack([_box(target[..., c], radius) for c in range(target.shape[2])], axis=-1)
    cov = np.empty((rows, cols, k, k), dtype=np.float32)
    for i in range(k):
        for j in range(i, k):
            value = _box(guide[..., i] * guide[..., j], radius) - mean_g[..., i] * mean_g[..., j]
            cov[..., i, j] = value
            cov[..., j, i] = value
    cross = np.empty((rows, cols, k, target.shape[2]), dtype=np.float32)
    for i in range(k):
        for c in range(target.shape[2]):
            cross[..., i, c] = (
                _box(guide[..., i] * target[..., c], radius) - mean_g[..., i] * mean_t[..., c]
            )
    eye = np.eye(k, dtype=np.float32)
    gain = solve_positive_definite(cov + eps * eye, cross + eps * prior.astype(np.float32))
    offset = mean_t - np.einsum("rck,rckd->rcd", mean_g, gain)
    gain = np.stack(
        [
            np.stack([_box(gain[..., i, c], radius) for c in range(gain.shape[3])], axis=-1)
            for i in range(k)
        ],
        axis=-2,
    )
    offset = np.stack([_box(offset[..., c], radius) for c in range(offset.shape[2])], axis=-1)
    return offset.astype(np.float32), gain.astype(np.float32)


def working_look(ws: Workspace, record: SectionRecord, look: SectionLook) -> np.ndarray:
    """The section in *look* on its unturned working copy: ``(rows, cols, 3)``, 0..1."""
    from langslice.core.sections.renders import render_slice

    source, _factor = ws.working_source(record.id)
    drawn = render_slice(ws, record, long_edge=max(source.size), look=look)
    flat = unorient(drawn, record.rotation_deg, record.flip).convert("RGB")
    if flat.size != source.size:
        flat = flat.resize(source.size, Image.Resampling.BILINEAR)
    return np.asarray(flat, dtype=np.float32) / 255.0


def section_look_gain(ws: Workspace, record: SectionRecord, drawn: np.ndarray) -> np.ndarray:
    """:func:`look_gain` over the whole working copy, *drawn* its :func:`working_look`."""
    source, _factor = ws.working_source(record.id)
    _names, planes = ws.section_channels(record.id)
    guide = np.stack([_at_size(np.asarray(plane), source.size) for plane in planes], axis=-1)
    target = np.asarray(drawn, dtype=np.float32)
    if drawn.dtype == np.uint8:
        target = target / 255.0
    return look_gain(target, guide.astype(np.float32) / 255.0)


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
    drawn: np.ndarray | None = None,
    prior: np.ndarray | None = None,
) -> NativePixels:
    """The section's pixels at working-copy points ``(x, y)`` (arrays of the picture's shape).

    Points are on the working copy before turn and flip, pixel centres at
    integers; the pixels are read from the file at its own resolution, shown
    in *look*. *drawn* is :func:`working_look` of the same look when the caller
    holds it already; *prior* is the look's gain (:func:`section_look_gain`)
    when windows read apart must meet without a seam.
    """
    from langslice.core.sections.channels import intensity_ranges

    source, _factor = ws.working_source(record.id)
    width, height = source.size
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    inside = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)
    if not inside.any():
        return NativePixels(np.zeros((*x.shape, 3), dtype=np.uint8), inside, 1.0)
    bx0 = max(0, int(math.floor(x[inside].min())) - MARGIN)
    by0 = max(0, int(math.floor(y[inside].min())) - MARGIN)
    bx1 = min(width, int(math.ceil(x[inside].max())) + MARGIN + 1)
    by1 = min(height, int(math.ceil(y[inside].max())) + MARGIN + 1)

    names, planes = ws.section_channels(record.id)
    guide = (
        np.stack(
            [_at_size(np.asarray(plane), (width, height))[by0:by1, bx0:bx1] for plane in planes],
            axis=-1,
        ).astype(np.float32)
        / 255.0
    )
    whole = working_look(ws, record, look) if drawn is None else drawn
    target = np.asarray(whole[by0:by1, bx0:bx1], dtype=np.float32)
    if whole.dtype == np.uint8:
        target = target / 255.0
    offset, gain = fit_look(target, guide, prior=prior)

    path = ws.image_path(record.id)
    file_w, file_h = file_size(path)
    fx, fy = file_w / float(width), file_h / float(height)
    px, py = (x + 0.5) * fx - 0.5, (y + 0.5) * fy - 0.5
    spacing = _spacing(px, py, inside)
    step = max(1, int(math.floor(spacing)))
    box = (
        int(math.floor(bx0 * fx)) - 2,
        int(math.floor(by0 * fy)) - 2,
        int(math.ceil(bx1 * fx)) + 2,
        int(math.ceil(by1 * fy)) + 2,
    )
    region = read_region(path, box, step)
    raw = window_planes(region.pages, tuple(names), intensity_ranges(ws, record.id))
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

    wx, wy = (x - bx0).astype(np.float32), (y - by0).astype(np.float32)

    def at_points(values: np.ndarray) -> np.ndarray:
        return cv2.remap(
            np.ascontiguousarray(values, dtype=np.float32),
            wx,
            wy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    k = guide.shape[2]
    out = np.stack([at_points(offset[..., c]) for c in range(3)], axis=-1)
    for i in range(k):
        for c in range(3):
            out[..., c] += at_points(gain[..., i, c]) * fine[..., i]
    rgb = (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return NativePixels(rgb=rgb, inside=inside, enlarged=1.0 / max(spacing, 1e-9))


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
    source, _factor = ws.working_source(record.id)
    width, height = source.size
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
    render = turned(source.size, record.rotation_deg)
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


def _at_size(plane: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (plane.shape[1], plane.shape[0]) == size:
        return plane
    return np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.LANCZOS))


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
    "FIT_EPS",
    "FIT_RADIUS",
    "NativePixels",
    "Region",
    "file_size",
    "fit_look",
    "framed_window",
    "look_gain",
    "read_region",
    "section_look_gain",
    "section_pixels",
    "solve_positive_definite",
    "unorient",
    "window_planes",
    "windowed",
    "working_look",
]
