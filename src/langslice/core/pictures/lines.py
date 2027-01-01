"""Atlas lines on a picture: a black or white core over a casing of the other, every one
rasterised by :func:`line_coverage`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from langslice.core.atlas.regions import PlaneSides, RegionSet
from langslice.core.pictures.borders import region_contours

CORE_RGB = {"black": (0, 0, 0), "white": (255, 255, 255)}
CASING_PX = 1.0
CORE_LIGHTNESS_SPLIT = 50.0
REGION_CONTEXT_ALPHA = 0.35
SUPERSAMPLE = 8
Polys = Sequence[np.ndarray]


@dataclass(frozen=True)
class Placing:
    """How atlas-native points land on a picture: times *scale* plus *offset* (canvas pixels),
    less a crop's *origin*, times *factor* (canvas to picture pixels)."""

    scale: float = 1.0
    offset: tuple[float, float] = (0.0, 0.0)
    origin: tuple[int, int] = (0, 0)
    factor: float = 1.0


IN_PLACE = Placing()


def casing_of(core: str) -> str:
    """The other of black and white."""
    return "white" if core == "black" else "black"


def border_words(core: str) -> str:
    """The caption words for a cased border: ``black, white-edged``."""
    return f"{core}, {casing_of(core)}-edged"


def border_core(color: str, rgb: np.ndarray, coverage: np.ndarray | None) -> str:
    """*color*, where ``auto`` is black on a picture pale under the *coverage*, else white."""
    if color != "auto":
        return color
    if coverage is None or not coverage.any():
        return "black"
    near = coverage.astype(np.float32)
    if near.shape != rgb.shape[:2]:
        near = cv2.resize(near, (rgb.shape[1], rgb.shape[0]))
    weights = cv2.dilate(near, np.ones((5, 5), np.float32))
    total = float(weights.sum())
    if total <= 0:
        return "black"
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0].astype(np.float64) * (100.0 / 255.0)
    mean = float((lightness * weights).sum() / total)
    return "black" if mean >= CORE_LIGHTNESS_SPLIT else "white"


def line_coverage(
    shape: tuple[int, ...], polys: Polys, thickness: float, at: Placing = IN_PLACE
) -> np.ndarray:
    """How much of each pixel of *shape* the closed polylines cover, float32 in [0, 1]."""
    rows, cols = int(shape[0]), int(shape[1])
    ink = np.zeros((rows * SUPERSAMPLE, cols * SUPERSAMPLE), dtype=np.uint8)
    width = max(1, round(thickness * SUPERSAMPLE))
    origin = (float(at.origin[0]), float(at.origin[1]))
    for poly in polys:
        points = np.round(
            ((poly * at.scale + np.asarray(at.offset, dtype=np.float64)) - origin)
            * at.factor
            * SUPERSAMPLE
            * 16.0
        ).astype(np.int32)
        cv2.polylines(
            ink, [points], isClosed=True, color=255, thickness=width, lineType=cv2.LINE_AA, shift=4
        )
    return cv2.resize(ink, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def cased_coverage(
    shape: tuple[int, ...], polys: Polys, thickness: float, at: Placing = IN_PLACE
) -> tuple[np.ndarray, np.ndarray]:
    """``(line, casing)`` coverage of *polys*; the casing is :data:`CASING_PX` wider."""
    if not len(polys):
        empty = np.zeros(tuple(shape[:2]), dtype=np.float32)
        return empty, empty.copy()
    line = line_coverage(shape, polys, thickness, at)
    return line, line_coverage(shape, polys, thickness + 2 * CASING_PX, at)


def lay_cased(
    canvas: np.ndarray, core: str, line: np.ndarray, casing: np.ndarray, alpha: float = 1.0
) -> None:
    """The cased line laid on *canvas* (uint8, in place): casing colour, then core colour, at
    *alpha*, on the pixels the line or its casing covers."""
    rows, cols = np.nonzero((casing != 0) | (line != 0))
    if not len(rows):
        return
    base = canvas[rows, cols].astype(np.float32)
    for coverage, ink in ((casing[rows, cols], casing_of(core)), (line[rows, cols], core)):
        weight = coverage[..., None] * float(alpha)
        base = base * (1.0 - weight) + np.asarray(CORE_RGB[ink], dtype=np.float32) * weight
    canvas[rows, cols] = np.rint(base).astype(np.uint8)


def region_polys(
    annotation: np.ndarray, regions: RegionSet, sides: PlaneSides | None = None
) -> list[np.ndarray]:
    """Smoothed outlines of each highlighted region in atlas-native pixels."""
    polys: list[np.ndarray] = []
    for mask in regions.masks(annotation, sides):
        if mask.any():
            polys.extend(region_contours(mask.astype(np.int32)).get(1, []))
    return polys


def zoom_box(zoom: Sequence[float] | None, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """``[x0, y0, x1, y1]`` fractions of *size* as a pixel crop box of at least 8 pixels; the
    whole of *size* without a zoom."""
    width, height = size
    if not zoom or len(zoom) != 4:
        return (0, 0, width, height)
    x0, x1 = sorted((float(zoom[0]), float(zoom[2])))
    y0, y1 = sorted((float(zoom[1]), float(zoom[3])))
    bx0 = int(np.clip(round(x0 * width), 0, width - 8))
    by0 = int(np.clip(round(y0 * height), 0, height - 8))
    bx1 = int(np.clip(round(x1 * width), bx0 + 8, width))
    by1 = int(np.clip(round(y1 * height), by0 + 8, height))
    return (bx0, by0, bx1, by1)
