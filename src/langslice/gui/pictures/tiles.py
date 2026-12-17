"""The Review tab's deep-zoom tiles: a section's overlay cut into a pyramid the page pans and zooms.

The page asks for a section's pyramid (``GET jobs/<n>/tiles/<section>``), then for each tile it
shows at a level of it, as OpenSeadragon counts levels: level ``max_level`` is the pyramid's full
size, each level below it half the one above, every level cut into :data:`TILE_PX` squares from its
top left. A tile is the section's pixels (JPEG) or the atlas borders over them (WebP with alpha),
both drawn by :class:`langslice.core.pictures.tiles.SectionTiles`."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np
from PIL import Image

from langslice.core.pictures.tiles import Pyramid, TileBox
from langslice.core.sections.tissue import SLIDE
from langslice.gui.pictures.drawing import PAGE, STAGE, BorderInk, Rgb
from langslice.gui.pictures.parts import border_layer

TILE_PX = 512
BASE_EDGE_PX = 1024


class TileLayer(StrEnum):
    """What a tile shows, by the extension the page asks for."""

    PIXELS = "jpg"
    BORDERS = "webp"


@dataclass(frozen=True)
class TiledSection:
    """One section's pyramid as the page reads it (``GET jobs/<n>/tiles/<section>``): its full
    size, tile size and number of levels below the full one; *base* is the overlay's content size
    a review box is a fraction of; *um_per_px* the micrometres one full-size pixel spans; *key*
    the section's render key, which changes when its registration does; *bright* whether the slide
    is bright, so the borders are dark."""

    section: str
    key: str
    width: int
    height: int
    tile: int
    max_level: int
    base: tuple[int, int]
    um_per_px: float
    bright: bool


class NoTile(LookupError):
    """A tile outside its section's pyramid."""


def tiled_section(
    section: str, key: str, pyramid: Pyramid, um_per_base_px: float, bright: bool
) -> TiledSection:
    """The page's facts of a section's *pyramid*."""
    width, height = pyramid.full_size
    levels = max(0, math.ceil(math.log2(max(width, height))))
    scale = 2**pyramid.levels_below
    return TiledSection(
        section,
        key,
        width,
        height,
        TILE_PX,
        levels,
        pyramid.base,
        um_per_base_px / scale,
        bright,
    )


def tile_box(pyramid: Pyramid, level: int, col: int, row: int) -> TileBox:
    """The overlay's content box of tile *col*, *row* at *level*; :class:`NoTile` past the edge."""
    width, height = pyramid.full_size
    top = max(0, math.ceil(math.log2(max(width, height))))
    if not 0 <= level <= top or col < 0 or row < 0:
        raise NoTile(f"There is no tile {level}/{col}_{row}.")
    shrink = 2 ** (top - level)
    level_w, level_h = math.ceil(width / shrink), math.ceil(height / shrink)
    x0, y0 = col * TILE_PX, row * TILE_PX
    if x0 >= level_w or y0 >= level_h:
        raise NoTile(f"There is no tile {level}/{col}_{row}.")
    size = (min(TILE_PX, level_w - x0), min(TILE_PX, level_h - y0))
    to_base = shrink / 2**pyramid.levels_below
    box = (
        x0 * to_base,
        y0 * to_base,
        (x0 + size[0]) * to_base,
        (y0 + size[1]) * to_base,
    )
    return TileBox(box, size)


def is_bright(fill: Rgb) -> bool:
    """Whether a slide of ground *fill* is bright."""
    return sum(fill) / 3 > SLIDE.bright_median


def border_tile(coverage: np.ndarray, bright: bool) -> Image.Image:
    """The borders' *coverage* as RGBA in the window's border ink, at full strength: the page sets
    their opacity."""
    ink: BorderInk = PAGE.lines if bright else STAGE.ink
    return border_layer(coverage, replace(ink, strength=1.0, small_floor=1.0))
