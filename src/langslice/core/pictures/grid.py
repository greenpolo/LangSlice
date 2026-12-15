"""The coordinate grid every zoom carries.

Lines at round steps are labelled with the pixel numbers of the WHOLE
(unzoomed) picture the zoom was cut from, so a position read off the grid is a
coordinate that ``zoom`` boxes and ``set_landmarks`` endpoints take on the zoom
or on its source alike. Thin dashed lines in one colour no other drawing uses
(atlas borders are black or white cased in the other, named in the caption;
landmark markers are cyan with white and black rings, folds magenta, a stale
marker orange), labels on a dark chip at every edge. Drawn on the content only,
never on the caption band.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from langslice.core.pictures.captions import font
from langslice.core.pictures.frame import Frame

GRID_STEPS = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000)
GRID_LINES = 12


class SourceFrame:
    """Where a zoom's pixels lie in the pixels of the whole (unzoomed) picture
    it was cut from: ``source = origin + (pixel + 0.5) * scale - 0.5`` per
    axis (pixel centres at integers, as every picture coordinate here)."""

    def __init__(self, origin: Any, scale: Any, shown: Any) -> None:
        self.origin = np.asarray(origin, dtype=float)
        self.scale = np.asarray(scale, dtype=float)
        self.shown = np.asarray(shown, dtype=float)

    def to_source(self, xy: Any) -> np.ndarray:
        return self.origin + (np.asarray(xy, dtype=float) + 0.5) * self.scale - 0.5

    def to_picture(self, xy: Any) -> np.ndarray:
        return (np.asarray(xy, dtype=float) + 0.5 - self.origin) / self.scale - 0.5

    def edge_to_picture(self, xy: Any) -> np.ndarray:
        """A box corner (a pixel EDGE: the left edge of pixel 0 is 0) in the
        whole picture's numbers, as the zoom's own edge coordinate."""
        return (np.asarray(xy, dtype=float) - self.origin) / self.scale

    @property
    def content(self) -> Frame:
        """The frame of the zoom's content, ``shown`` pixels from the top left."""
        return Frame((int(self.shown[0]), int(self.shown[1])))

    def paint(self, image: Image.Image, frame: Frame) -> dict[str, int]:
        """The grid drawn on *image* in place over *frame*'s content (a
        :class:`~langslice.core.pictures.layer.Layer`); ``{"step": ...}`` in
        source pixels."""
        return draw_grid(image, self, frame.size)

    def covers(self) -> list[float]:
        """``[x0, y0, x1, y1]``: the source pixels the zoom's content spans."""
        low, high = self.to_source([0, 0]), self.to_source(self.shown - 1)
        return [float(v) for v in (*low, *high)]


def source_frame(recipe: dict[str, Any] | None) -> SourceFrame | None:
    """The :class:`SourceFrame` of a zoomed picture's *recipe* (its window on
    the unzoomed picture, else the box a crop was cut at); None for a picture
    that is itself whole, whose pixels are its own."""
    if not recipe:
        return None
    shown = recipe.get("shown")
    args = recipe.get("args") or {}
    if not shown or min(shown) <= 0:
        return None
    if recipe.get("renderer") == "crop":
        box = args.get("box")
        if not box:
            return None
        low, high = np.asarray(box[:2], dtype=float), np.asarray(box[2:], dtype=float)
    else:
        window, base = args.get("zoom"), recipe.get("base")
        if not window or not base:
            return None
        low = np.asarray(window[:2], dtype=float) * base
        high = np.asarray(window[2:], dtype=float) * base
    scale = (high - low) / np.asarray(shown, dtype=float)
    return SourceFrame(low, scale, shown)


def grid_step(extent: float) -> int:
    """The round step (pixels) that puts at most :data:`GRID_LINES` lines along
    *extent* source pixels, and so about six or more."""
    for step in GRID_STEPS:
        if extent / step <= GRID_LINES:
            return step
    return GRID_STEPS[-1]


GRID_COLOUR = "#7dff3a"
CHIP_COLOUR = "#101010"
DASH = 4


def _dashed(
    draw: ImageDraw.ImageDraw, start: tuple[float, float], stop: tuple[float, float], vertical: bool
) -> None:
    length = int(stop[1] - start[1]) if vertical else int(stop[0] - start[0])
    for offset in range(0, max(length, 0), 2 * DASH):
        a = offset + 1
        b = min(offset + DASH, length)
        if vertical:
            draw.line([(start[0], start[1] + a), (start[0], start[1] + b)], fill=GRID_COLOUR)
        else:
            draw.line([(start[0] + a, start[1]), (start[0] + b, start[1])], fill=GRID_COLOUR)


def _label(
    draw: ImageDraw.ImageDraw, font, text: str, x: float, y: float, width: int, height: int
) -> None:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    w, h = right - left + 4, bottom - top + 4
    x = min(max(x, 0), width - w)
    y = min(max(y, 0), height - h)
    draw.rectangle((x, y, x + w - 1, y + h - 1), fill=CHIP_COLOUR)
    draw.text((x + 2 - left, y + 2 - top), text, fill=GRID_COLOUR, font=font)


def draw_grid(image: Image.Image, frame: SourceFrame, size: tuple[int, int]) -> dict[str, int]:
    """Draw the grid on *image* in place, over its content (*size* pixels
    from the top left); returns ``{"step": ...}`` in source pixels."""
    width, height = size
    low, high = frame.to_source([-0.5, -0.5]), frame.to_source([width - 0.5, height - 0.5])
    step = grid_step(float(max(high - low)))
    draw = ImageDraw.Draw(image)
    face = font(max(11, min(16, round(min(width, height) / 45))))
    xs = [step * k for k in range(math.ceil(low[0] / step), math.floor(high[0] / step) + 1)]
    ys = [step * k for k in range(math.ceil(low[1] / step), math.floor(high[1] / step) + 1)]
    for g in xs:
        px = float(frame.to_picture([g, low[1]])[0])
        _dashed(draw, (px, 0), (px, height), vertical=True)
    for g in ys:
        py = float(frame.to_picture([low[0], g])[1])
        _dashed(draw, (0, py), (width, py), vertical=False)
    for g in xs:
        px = float(frame.to_picture([g, low[1]])[0])
        _label(draw, face, f"{g}", px + 2, 0, width, height)
        _label(draw, face, f"{g}", px + 2, height, width, height)
    for g in ys:
        py = float(frame.to_picture([low[0], g])[1])
        _label(draw, face, f"{g}", 0, py + 2, width, height)
        _label(draw, face, f"{g}", width, py + 2, width, height)
    return {"step": step}
