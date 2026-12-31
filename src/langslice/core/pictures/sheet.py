"""Several pictures tiled into one sheet."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw

from langslice.core.pictures.captions import caption, caption_font, wrap_caption

RENDERER = "sheet"
MAX_TILES = 16
GAP_PX = 6
HEADER_PX = 20
BACKGROUND = (24, 24, 24)


@dataclass(frozen=True)
class Tile:
    """One picture to tile: its image, its saved number (None if unsaved) and a short label."""

    image: Image.Image
    number: int | None
    label: str


@dataclass(frozen=True)
class Sheet:
    """A tiled sheet: the captioned image and the scale each tile was shrunk by."""

    image: Image.Image
    scale: float


def grid(count: int, aspect: float) -> tuple[int, int]:
    """``(columns, rows)`` for *count* tiles of *aspect* that keeps the sheet closest to square."""
    best: tuple[float, int, int] | None = None
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        score = abs(math.log(max((columns * aspect) / rows, 1e-6)))
        if best is None or score < best[0]:
            best = (score, columns, rows)
    assert best is not None
    return best[1], best[2]


def tile(tiles: Sequence[Tile], long_edge: int, *, title: str, columns: int | None = None) -> Sheet:
    """*tiles* in one picture of long edge at most *long_edge*, titled, in *columns* columns
    (None: the sheet closest to square)."""
    if not tiles:
        raise ValueError("a sheet tiles at least one picture")
    cell_w = max(picture.image.width for picture in tiles)
    cell_h = max(picture.image.height for picture in tiles)
    if columns is None:
        columns, rows = grid(len(tiles), cell_w / max(cell_h + HEADER_PX, 1))
    else:
        columns = max(1, min(int(columns), len(tiles)))
        rows = math.ceil(len(tiles) / columns)
    scale = min(
        1.0,
        (long_edge - (columns + 1) * GAP_PX) / max(columns * cell_w, 1),
        (long_edge - (rows + 1) * GAP_PX - rows * HEADER_PX) / max(rows * cell_h, 1),
    )
    scale = max(scale, 0.05)
    width = int(round(columns * cell_w * scale)) + (columns + 1) * GAP_PX
    height = int(round(rows * cell_h * scale)) + rows * HEADER_PX + (rows + 1) * GAP_PX
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    face = caption_font()
    for index, picture in enumerate(tiles):
        column, row = index % columns, index // columns
        x0 = GAP_PX + column * (int(round(cell_w * scale)) + GAP_PX)
        y0 = GAP_PX + row * (int(round(cell_h * scale)) + HEADER_PX + GAP_PX)
        size = (
            max(1, int(round(picture.image.width * scale))),
            max(1, int(round(picture.image.height * scale))),
        )
        shrunk = picture.image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        named = picture.label
        if picture.number is not None:
            named = f"picture {picture.number}  {picture.label}"
        header = wrap_caption(named, face, int(round(cell_w * scale)) - 4).split("\n")[0]
        draw.text((x0 + 2, y0 + 3), header, fill=(255, 255, 255), font=face)
        sheet.paste(shrunk, (x0, y0 + HEADER_PX))
    return Sheet(image=caption(sheet, title), scale=scale)
