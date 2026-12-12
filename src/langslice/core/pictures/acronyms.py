"""Region borders and names drawn from a label image on any picture.

A picture that knows the atlas region under each of its pixels (a placement
picture's labels layer, :func:`langslice.core.pictures.layers.labels_layer`,
or a section's own pixels carried through its registration) can show where
its regions meet (:func:`label_borders`) and what each one is
(:func:`with_acronyms`): each region's name written once in each of its
parts large enough, at the point deepest inside it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from langslice.core.pictures.captions import font


@dataclass(frozen=True)
class AcronymStyle:
    """How names are written: *size_px* high, *fill* with a *stroke_px*
    outline of *stroke*, in each part of a region of at least *min_area_px*
    pixels whose deepest point lies *size_px* / 2 inside it."""

    size_px: int = 13
    fill: tuple[int, int, int] = (255, 255, 255)
    stroke: tuple[int, int, int] = (0, 0, 0)
    stroke_px: int = 2
    min_area_px: int = 300


ACRONYMS = AcronymStyle()


@dataclass(frozen=True)
class BorderStyle:
    """How borders are drawn: *colour*, *width_px* wide, at *alpha*."""

    colour: tuple[int, int, int] = (255, 230, 60)
    width_px: int = 1
    alpha: float = 0.9


BORDERS = BorderStyle()


def label_borders(labels: np.ndarray) -> np.ndarray:
    """Bool, the label image's size: the pixels whose right or lower
    neighbour holds another label."""
    held = np.asarray(labels)
    edge = np.zeros(held.shape, dtype=bool)
    edge[:, :-1] |= held[:, :-1] != held[:, 1:]
    edge[:-1, :] |= held[:-1, :] != held[1:, :]
    return edge


def with_borders(
    image: Image.Image, labels: np.ndarray, style: BorderStyle = BORDERS
) -> Image.Image:
    """A copy of *image* with the borders of *labels* (its size) drawn on it."""
    edge = label_borders(labels).astype(np.uint8)
    if style.width_px > 1:
        side = 2 * (style.width_px // 2) + 1
        edge = cv2.dilate(edge, np.ones((side, side), np.uint8))
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    on = edge > 0
    ink = np.asarray(style.colour, dtype=np.float32)
    pixels[on] = pixels[on] * (1.0 - style.alpha) + ink * style.alpha
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")


def with_acronyms(
    image: Image.Image,
    labels: np.ndarray,
    names: Mapping[int, str],
    style: AcronymStyle = ACRONYMS,
) -> Image.Image:
    """A copy of *image* with each region of *labels* (its size; 0 is none)
    named by *names* (id to name; an id without one is left unnamed), once in
    each part of it that is large enough."""
    held = np.asarray(labels)
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    face = font(style.size_px)
    for region in np.unique(held):
        name = names.get(int(region))
        if not region or not name:
            continue
        inside = (held == region).astype(np.uint8)
        count, parts, stats, _ = cv2.connectedComponentsWithStats(inside, connectivity=8)
        for part in range(1, count):
            if int(stats[part, cv2.CC_STAT_AREA]) < style.min_area_px:
                continue
            x0, y0 = int(stats[part, cv2.CC_STAT_LEFT]), int(stats[part, cv2.CC_STAT_TOP])
            w, h = int(stats[part, cv2.CC_STAT_WIDTH]), int(stats[part, cv2.CC_STAT_HEIGHT])
            piece = np.pad((parts[y0 : y0 + h, x0 : x0 + w] == part).astype(np.uint8), 1)
            depth = cv2.distanceTransform(piece, cv2.DIST_L2, 5)
            row, col = np.unravel_index(int(np.argmax(depth)), depth.shape)
            if float(depth[row, col]) < style.size_px / 2:
                continue
            draw.text(
                (x0 + int(col) - 1, y0 + int(row) - 1),
                name,
                fill=style.fill,
                font=face,
                anchor="mm",
                stroke_width=style.stroke_px,
                stroke_fill=style.stroke,
            )
    return out
