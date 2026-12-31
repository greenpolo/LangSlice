"""A section's image as the run viewer's deep-zoom pyramid: JPEG tiles in display pixels.

Level 0 is the image file at its own resolution (or reduced by a power of two, ``skip``),
turned and flipped as LangSlice shows the section; level ``L`` is level 0 reduced ``2 ** L``
times by area averaging. The file is read a block at a time: a block of ``2 ** block_levels``
level-0 tiles a side (with a margin, so the tiles' overlaps come out of the same block) gives
the tiles of levels 0 to ``block_levels`` at once, and the coarser levels come from the whole
image at ``block_levels``, held in memory. A windowable TIFF is read window by window
(:func:`langslice.core.sections.native.read_region`, a working copy's from its slide);
any other file is decoded once. The
file's samples become tile values as they become the working planes
(:func:`langslice.core.sections.native.window_planes`), 0 to 255.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from langslice.core.geometry.affine import turned
from langslice.core.maps.section_maps import section_grid
from langslice.core.sections.channels import intensity_ranges
from langslice.core.sections.native import (
    MAX_READ_PIXELS,
    read_original,
    read_region,
    window_planes,
    windowed,
)
from langslice.core.sections.reading import IntensityRange, page_count, read_pages
from langslice.core.sections.slides import OriginalScene

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace


@dataclass(frozen=True)
class Tiling:
    """The pyramid's shape and how it is built.

    Tiles are ``size_px`` level pixels square, each extended by ``overlap_px`` on every side
    that is not the image's edge (Deep Zoom's convention). A block of ``2 ** block_levels``
    tiles a side is read and reduced at once; the whole image at that level is held for the
    coarser levels. A read of the file holds at most ``chunk_max_px`` file pixels a side.
    ``max_skip`` is the most halvings of the file a pixel-size cap may ask for.
    """

    size_px: int = 512
    overlap_px: int = 1
    block_levels: int = 2
    chunk_max_px: int = 4096
    max_skip: int = 6


TILING = Tiling()


def shift(dx: float, dy: float) -> np.ndarray:
    """3x3 on ``[x, y, 1]``: a translation."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Orientation:
    """How a section's file lies on its display: turned by ``rotation_deg`` then flipped.

    ``to_display`` is 3x3 on continuous ``[x, y, 1]`` (pixel ``(i, j)`` covers ``[i, i + 1) x
    [j, j + 1)``) from the file onto the display at the file's resolution, made from
    LangSlice's own grids of the section (:func:`section_grid`, as stored and as shown);
    ``size`` is the display's ``(width, height)``.
    """

    file_size: tuple[int, int]
    size: tuple[int, int]
    to_display: np.ndarray

    @classmethod
    def of(cls, file_size: tuple[int, int], rotation_deg: int, flip: bool) -> Orientation:
        """The orientation of a file of *file_size* shown turned by *rotation_deg*, *flip*."""
        size = turned(file_size, rotation_deg)
        stored = section_grid(
            file_size, size, rotation_deg, flip, space="stored", spacing_mm=1.0
        ).affine
        shown = section_grid(
            size, size, rotation_deg, flip, space="oriented", spacing_mm=1.0
        ).affine
        centres = np.linalg.inv(shown) @ stored
        exact = np.rint(shift(0.5, 0.5) @ centres @ shift(-0.5, -0.5))
        return cls((int(file_size[0]), int(file_size[1])), size, exact)

    def file_box(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """The file pixels ``(x0, y0, x1, y1)`` under the display box *box*."""
        x0, y0, x1, y1 = box
        corners = np.array([[x0, y0, 1.0], [x1, y1, 1.0]]).T
        back = np.linalg.inv(self.to_display) @ corners
        low = np.rint(back.min(axis=1)).astype(int)
        high = np.rint(back.max(axis=1)).astype(int)
        return int(low[0]), int(low[1]), int(high[0]), int(high[1])

    def orient(self, planes: np.ndarray) -> np.ndarray:
        """File-oriented planes ``(channels, rows, cols)`` as the display shows them."""
        linear = self.to_display[:2, :2]
        swapped = linear[0, 0] == 0.0
        held = planes.transpose(0, 2, 1) if swapped else planes
        along_x = linear[0, 1] if swapped else linear[0, 0]
        along_y = linear[1, 0] if swapped else linear[1, 1]
        if along_x < 0:
            held = held[:, :, ::-1]
        if along_y < 0:
            held = held[:, ::-1, :]
        return np.ascontiguousarray(held)


@dataclass
class Source:
    """One section file's pixels as working-plane values (float32, 0 to 255, one plane per
    channel): a windowable TIFF read window by window, any other file decoded once per pass."""

    path: str
    names: tuple[str, ...]
    ranges: dict[str, IntensityRange]
    pages: int
    file_size: tuple[int, int]
    decoded: list[np.ndarray] | None = field(default=None, repr=False)
    is_windowed: bool = False
    original: OriginalScene | None = None

    @classmethod
    def open(cls, workspace: Workspace, section_id: str) -> Source:
        """The file of *section_id*, with its channels as the workspace reads them."""
        path = workspace.image_path(section_id)
        names = tuple(workspace.channel_names(section_id))
        ranges = intensity_ranges(workspace, section_id)
        original = workspace.originals.get(section_id)
        size = workspace.file_size(section_id)
        is_windowed = original is not None or windowed(path)
        return cls(path, names, ranges, page_count(path), size, None, is_windowed, original)

    @contextlib.contextmanager
    def loaded(self) -> Iterator[Source]:
        """Decode a non-windowed file once for the duration of a tile pass, then release it."""
        if self.is_windowed or self.decoded is not None:
            yield self
            return
        self.decoded = read_pages(self.path)
        try:
            yield self
        finally:
            self.decoded = None

    def planes(self, box: tuple[int, int, int, int]) -> np.ndarray:
        """The file pixels in *box* ``(x0, y0, x1, y1)``, ``(channels, rows, cols)``."""
        x0, y0, x1, y1 = box
        if self.is_windowed:
            region = (
                read_region(self.path, box, 1)
                if self.original is None
                else read_original(self.original, box, 1)
            )
            if region.stride != 1 or region.downsample != 1.0:
                raise ValueError(f"{self.path}: a window of {box} was not read at full resolution")
            pages = region.pages
        else:
            held = self.decoded if self.decoded is not None else read_pages(self.path)
            pages = [page[y0:y1, x0:x1] for page in held]
        if len(pages) == 1 and pages[0].dtype == np.uint8:
            page = pages[0]
            if page.ndim == 2:
                return np.ascontiguousarray(page[None], dtype=np.float32)
            if self.names == ("gray",):
                return np.ascontiguousarray(page[None, ..., 0], dtype=np.float32)
            return np.ascontiguousarray(page[..., :3].transpose(2, 0, 1), dtype=np.float32)
        planes = window_planes(pages, self.names, self.ranges)
        stacked = np.stack(planes).astype(np.float32, copy=False)
        stacked *= np.float32(255.0)
        return stacked

    def chunk_px(self, skip: int) -> int:
        """File pixels a side of one read: as many as one read takes, whole halvings."""
        pixels = MAX_READ_PIXELS / float(max(1, self.pages))
        edge = min(TILING.chunk_max_px, int(math.sqrt(pixels)))
        unit = 1 << skip
        return max(unit, edge // unit * unit)


def halve(planes: np.ndarray) -> np.ndarray:
    """*planes* ``(channels, rows, cols)`` at half size by area averaging; an odd last row
    or column is averaged on its own."""
    rows, cols = planes.shape[1:]
    if rows % 2:
        planes = np.concatenate([planes, planes[:, -1:, :]], axis=1)
    if cols % 2:
        planes = np.concatenate([planes, planes[:, :, -1:]], axis=2)
    size = (planes.shape[2] // 2, planes.shape[1] // 2)
    return np.stack(
        [
            cv2.resize(np.ascontiguousarray(plane), size, interpolation=cv2.INTER_AREA)
            for plane in planes
        ]
    )


def reduced(planes: np.ndarray, times: int) -> np.ndarray:
    """*planes* halved *times* times."""
    for _ in range(times):
        planes = halve(planes)
    return planes


@dataclass(frozen=True)
class Pyramid:
    """One section's levels: level 0 of ``size`` display pixels (the file reduced ``2 **
    skip`` times), ``count`` levels, the last one fitting in one tile."""

    orientation: Orientation
    skip: int
    size: tuple[int, int]
    count: int

    @classmethod
    def of(cls, orientation: Orientation, skip: int) -> Pyramid:
        """The pyramid of a section shown as *orientation*, the file reduced *skip* times."""
        width, height = orientation.size
        unit = 1 << skip
        size = (max(1, -(-width // unit)), max(1, -(-height // unit)))
        count = 1
        while max(-(-size[0] // (1 << (count - 1))), -(-size[1] // (1 << (count - 1)))) > (
            TILING.size_px
        ):
            count += 1
        return cls(orientation, skip, size, count)

    @property
    def block_levels(self) -> int:
        """The levels one block makes (0 to this)."""
        return min(TILING.block_levels, self.count - 1)

    def level_size(self, level: int) -> tuple[int, int]:
        """Level *level*'s ``(width, height)``."""
        unit = 1 << level
        return -(-self.size[0] // unit), -(-self.size[1] // unit)

    def tiles(self, level: int) -> tuple[int, int]:
        """Level *level*'s ``(columns, rows)`` of tiles."""
        width, height = self.level_size(level)
        return -(-width // TILING.size_px), -(-height // TILING.size_px)

    def tile_box(self, level: int, col: int, row: int) -> tuple[int, int, int, int]:
        """The level pixels ``(x0, y0, x1, y1)`` of tile ``(col, row)``, its overlap included."""
        width, height = self.level_size(level)
        size, overlap = TILING.size_px, TILING.overlap_px
        x0 = col * size - (overlap if col > 0 else 0)
        y0 = row * size - (overlap if row > 0 else 0)
        return (
            x0,
            y0,
            min((col + 1) * size + overlap, width),
            min((row + 1) * size + overlap, height),
        )

    def blocks(self) -> list[tuple[int, int]]:
        """Every block ``(bx, by)``, row by row."""
        span = TILING.size_px << self.block_levels
        cols = -(-self.size[0] // span)
        rows = -(-self.size[1] // span)
        return [(bx, by) for by in range(rows) for bx in range(cols)]

    def thumb_level(self, long_edge_px: int) -> int:
        """The coarsest level whose long edge is still *long_edge_px* or more (0 when none)."""
        level = 0
        while level + 1 < self.count and max(self.level_size(level + 1)) >= long_edge_px:
            level += 1
        return level


def read_display(source: Source, pyramid: Pyramid, box: tuple[int, int, int, int]) -> np.ndarray:
    """Level-0 display pixels *box* ``(x0, y0, x1, y1)``, ``(channels, rows, cols)`` float32."""
    orientation, skip = pyramid.orientation, pyramid.skip
    unit = 1 << skip
    width, height = orientation.size
    x0, y0, x1, y1 = box
    fx0, fy0 = x0 * unit, y0 * unit
    fx1, fy1 = min(x1 * unit, width), min(y1 * unit, height)
    step = source.chunk_px(skip)
    if fx1 - fx0 <= step and fy1 - fy0 <= step:
        shown = orientation.orient(source.planes(orientation.file_box((fx0, fy0, fx1, fy1))))
        if shown.shape[1:] != (fy1 - fy0, fx1 - fx0):
            raise ValueError(f"{source.path}: read {shown.shape[1:]} for {fy1 - fy0, fx1 - fx0}")
        return reduced(shown, skip)
    out: np.ndarray | None = None
    for cy in range(fy0, fy1, step):
        for cx in range(fx0, fx1, step):
            cx1, cy1 = min(cx + step, fx1), min(cy + step, fy1)
            shown = orientation.orient(source.planes(orientation.file_box((cx, cy, cx1, cy1))))
            if shown.shape[1:] != (cy1 - cy, cx1 - cx):
                raise ValueError(f"{source.path}: read {shown.shape[1:]} for {cy1 - cy, cx1 - cx}")
            small = reduced(shown, skip)
            if out is None:
                out = np.empty((small.shape[0], y1 - y0, x1 - x0), dtype=np.float32)
            top, left = (cy - fy0) // unit, (cx - fx0) // unit
            out[:, top : top + small.shape[1], left : left + small.shape[2]] = small
    assert out is not None
    return out


Encode = Callable[[int, int, int, np.ndarray], list[tuple[str, bytes]]]
"""``(level, col, row, tile planes) -> [(entry name, bytes), ...]``."""


@dataclass
class Block:
    """What one block gave: its tiles' entries and its part of the whole levels kept."""

    entries: list[tuple[str, bytes]]
    kept: dict[int, tuple[int, int, np.ndarray]]


def as_bytes(planes: np.ndarray) -> np.ndarray:
    """Planes rounded to 8 bits."""
    return np.clip(np.rint(planes), 0, 255).astype(np.uint8)


def cut_tiles(
    pyramid: Pyramid,
    level: int,
    planes: np.ndarray,
    origin: tuple[int, int],
    cols: range,
    rows: range,
    encode: Encode,
) -> list[tuple[str, bytes]]:
    """The tiles *cols* x *rows* of *level*, cut from *planes* (level pixels from *origin*)."""
    entries: list[tuple[str, bytes]] = []
    for row in rows:
        for col in cols:
            x0, y0, x1, y1 = pyramid.tile_box(level, col, row)
            tile = planes[:, y0 - origin[1] : y1 - origin[1], x0 - origin[0] : x1 - origin[0]]
            if tile.shape[1:] != (y1 - y0, x1 - x0):
                raise ValueError(f"tile {level}/{col}_{row} is {tile.shape[1:]}")
            entries += encode(level, col, row, tile)
    return entries


def block(
    source: Source, pyramid: Pyramid, at: tuple[int, int], keep_from: int, encode: Encode
) -> Block:
    """The block *at* ``(bx, by)``: its tiles of levels 0 to ``block_levels``, and its part of
    each level from *keep_from* to ``block_levels``, rounded to 8 bits."""
    top = pyramid.block_levels
    span = TILING.size_px << top
    margin = 1 << top
    bx, by = at
    width, height = pyramid.size
    ax0, ay0 = max(0, bx * span - margin), max(0, by * span - margin)
    ax1, ay1 = min(width, (bx + 1) * span + margin), min(height, (by + 1) * span + margin)
    planes = read_display(source, pyramid, (ax0, ay0, ax1, ay1))
    entries: list[tuple[str, bytes]] = []
    kept: dict[int, tuple[int, int, np.ndarray]] = {}
    for level in range(top + 1):
        if level:
            planes = halve(planes)
        origin = (ax0 >> level, ay0 >> level)
        per = 1 << (top - level)
        cols, rows = pyramid.tiles(level)
        entries += cut_tiles(
            pyramid,
            level,
            planes,
            origin,
            range(bx * per, min((bx + 1) * per, cols)),
            range(by * per, min((by + 1) * per, rows)),
            encode,
        )
        if level >= keep_from:
            level_w, level_h = pyramid.level_size(level)
            kx0, ky0 = (bx * span) >> level, (by * span) >> level
            kx1 = min(((bx + 1) * span) >> level, level_w)
            ky1 = min(((by + 1) * span) >> level, level_h)
            part = planes[:, ky0 - origin[1] : ky1 - origin[1], kx0 - origin[0] : kx1 - origin[0]]
            kept[level] = (kx0, ky0, as_bytes(part))
    return Block(entries, kept)


def upper_levels(
    pyramid: Pyramid, whole: np.ndarray, encode: Encode
) -> Iterator[tuple[int, np.ndarray, list[tuple[str, bytes]]]]:
    """``(level, its whole image, its tiles)`` of each level above ``block_levels``, from
    *whole*, the image at ``block_levels``."""
    planes = whole.astype(np.float32)
    for level in range(pyramid.block_levels + 1, pyramid.count):
        planes = halve(planes)
        cols, rows = pyramid.tiles(level)
        yield (
            level,
            planes,
            cut_tiles(pyramid, level, planes, (0, 0), range(cols), range(rows), encode),
        )
