"""Atlas lines drawn on a picture: the one rasteriser and the border colours.

Every atlas border a picture draws is a cased line (a core of black or white
over a casing of the other) rasterised by :func:`line_coverage` at the
picture's own resolution, so a drawn line and a saved borders layer cannot
disagree.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from langslice.core.atlas.borders import region_contours
from langslice.core.atlas.regions import PlaneSides, RegionSet

AUTO_BORDER_COLOR = "auto"

BORDER_CORES = ("black", "white")
_CORE_RGB = {"black": (0, 0, 0), "white": (255, 255, 255)}
CASING_PX = 1.0
CORE_LIGHTNESS_SPLIT = 50.0


def casing_of(core: str) -> str:
    """The outline colour of a core colour: the other of black and white."""
    return "white" if core == "black" else "black"


def border_words(core: str) -> str:
    """The caption words for a cased border: ``black, white-edged``."""
    return f"{core}, {casing_of(core)}-edged"


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(
        np.float64
    )


def pick_border_core(rgb: np.ndarray, coverage: np.ndarray) -> str:
    """``black`` for a pale picture, ``white`` for a dark one.

    Mean CIELAB lightness (0-100) of *rgb* under and around the lines
    (*coverage* in [0, 1], *rgb*'s shape, dilated here), weighted by coverage;
    at or above :data:`CORE_LIGHTNESS_SPLIT` the core is black. No coverage:
    black.
    """
    if coverage.shape != rgb.shape[:2]:
        coverage = cv2.resize(coverage.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    weights = cv2.dilate(coverage.astype(np.float32), np.ones((5, 5), np.float32))
    total = float(weights.sum())
    if total <= 0:
        return "black"
    lightness = _lab(rgb[..., :3])[..., 0] * (100.0 / 255.0)
    mean = float((lightness * weights).sum() / total)
    return "black" if mean >= CORE_LIGHTNESS_SPLIT else "white"


def validate_border_thickness(thickness: float) -> float:
    """*thickness* in 0.25..8 output-image pixels, or a ``ValueError``."""
    if (
        isinstance(thickness, bool)
        or not isinstance(thickness, (int, float))
        or not math.isfinite(thickness)
        or not 0.25 <= thickness <= 8
    ):
        raise ValueError("border_thickness must be a number from 0.25 to 8 output pixels")
    return float(thickness)


def resolve_border_color(
    color: str,
    thickness: float,
    *,
    rgb: np.ndarray | None = None,
    coverage: np.ndarray | None = None,
) -> tuple[str, float]:
    """``(core, thickness)``: the core colour (``black`` or ``white``) and a
    validated thickness. :data:`AUTO_BORDER_COLOR` picks the core from *rgb*
    and *coverage*, which may be omitted only when no line will be drawn."""
    if not isinstance(color, str):
        raise ValueError("border_color must be 'auto', 'black' or 'white'")
    value = color.strip().lower()
    valid_thickness = validate_border_thickness(thickness)
    if value == AUTO_BORDER_COLOR:
        if rgb is None or coverage is None or not coverage.any():
            return "black", valid_thickness
        return pick_border_core(rgb, coverage), valid_thickness
    if value not in BORDER_CORES:
        raise ValueError("border_color must be 'auto', 'black' or 'white'")
    return value, valid_thickness


def composite_cased(
    base: np.ndarray,
    core: str,
    *,
    casing: np.ndarray,
    line: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """*base* (float, rows x cols x 3) with a cased line laid on it: the
    casing coverage in the casing colour, then the core coverage in the core
    colour, both at *alpha*."""
    for coverage, ink in ((casing, casing_of(core)), (line, core)):
        weight = coverage[..., None] * float(alpha)
        base = base * (1.0 - weight) + np.asarray(_CORE_RGB[ink], dtype=np.float32) * weight
    return base


def cased_coverage(
    shape: tuple[int, ...],
    polys: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    thickness: float,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
    origin: tuple[int, int] = (0, 0),
    factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """``(line, casing)`` coverage of *polys*: the core line of *thickness*
    and the casing :data:`CASING_PX` wider on each side, both float32 in
    [0, 1] from :func:`line_coverage` (zeros without polylines)."""
    if not len(polys):
        empty = np.zeros(tuple(shape[:2]), dtype=np.float32)
        return empty, empty.copy()
    kwargs = {"scale": scale, "offset": offset, "origin": origin, "factor": factor}
    line = line_coverage(shape, list(polys), thickness=thickness, **kwargs)
    casing = line_coverage(shape, list(polys), thickness=thickness + 2 * CASING_PX, **kwargs)
    return line, casing


def lay_cased(
    canvas: np.ndarray,
    core: str,
    *,
    line: np.ndarray,
    casing: np.ndarray,
    alpha: float = 1.0,
) -> None:
    """The cased line (:func:`composite_cased`) laid on *canvas* (uint8, in
    place) from its coverage, *alpha* below 1 faint."""
    blended = composite_cased(
        canvas.astype(np.float32), core, casing=casing, line=line, alpha=alpha
    )
    canvas[:] = np.rint(blended).astype(np.uint8)


def draw_polys(
    canvas: np.ndarray,
    polys: list[np.ndarray],
    core: str,
    *,
    thickness: float = 1,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
    origin: tuple[int, int] = (0, 0),
    factor: float = 1.0,
    alpha: float = 1.0,
) -> None:
    """Closed x/y polylines, cased, anti-aliased at OUTPUT resolution.

    Each point runs its own frame -> canvas (*scale*, *offset*), minus the
    zoom crop's *origin*, times *factor* (canvas px -> output px); sub-pixel
    via OpenCV's 4-bit shift. The line is the *core* colour of *thickness*
    over a casing of the other colour :data:`CASING_PX` wider each side;
    *alpha* below 1 draws both faint (context under highlighted regions).
    """
    line, casing = cased_coverage(
        canvas.shape[:2],
        polys,
        thickness=thickness,
        scale=scale,
        offset=offset,
        origin=origin,
        factor=factor,
    )
    lay_cased(canvas, core, line=line, casing=casing, alpha=alpha)


def line_coverage(
    shape: tuple[int, ...],
    polys: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    thickness: float = 1,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
    origin: tuple[int, int] = (0, 0),
    factor: float = 1.0,
) -> np.ndarray:
    """How much of each output pixel the polylines cover, float32 in [0, 1].

    The one rasteriser of every atlas border a picture draws, in
    :func:`draw_polys` and the border layer, so the two cannot disagree.
    *shape* is ``(rows, cols)``; the chain is :func:`draw_polys`'s.
    """
    ox, oy = float(origin[0]), float(origin[1])
    rows, cols = int(shape[0]), int(shape[1])
    supersample = 8
    target = np.zeros((rows * supersample, cols * supersample), dtype=np.uint8)
    for poly in polys:
        points = np.round(
            ((poly * scale + np.asarray(offset, dtype=np.float64)) - (ox, oy))
            * factor
            * supersample
            * 16.0
        ).astype(np.int32)
        cv2.polylines(
            target,
            [points],
            True,
            255,
            max(1, round(thickness * supersample)),
            cv2.LINE_AA,
            4,
        )
    return (
        cv2.resize(
            target,
            (cols, rows),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        / 255.0
    )


REGION_CONTEXT_ALPHA = 0.35


def region_polys(
    annotation: np.ndarray,
    regions: RegionSet,
    sides: PlaneSides | None = None,
) -> list[np.ndarray]:
    """Smoothed outlines of each highlighted region, in atlas-native pixels.

    Each region is the union of its ids (itself and descendants), traced and
    smoothed like the region outlines. An entry with a side
    (``"<acronym>:left"``) keeps only that side of the plane (*sides*).
    """
    polys: list[np.ndarray] = []
    for mask in regions.masks(annotation, sides):
        if mask.any():
            polys.extend(region_contours(mask.astype(np.int32)).get(1, []))
    return polys


def zoom_box(zoom: list[float] | None, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """``[x0, y0, x1, y1]`` fractions of the canvas as a pixel crop box.

    Anything that is not four numbers (an empty list, the default) is the
    whole canvas. The box is ordered, clamped and at least 8 px, so a
    mistyped fraction costs magnification, not a crash.
    """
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
