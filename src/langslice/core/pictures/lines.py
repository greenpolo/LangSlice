"""Atlas lines drawn on a picture: the one rasteriser and the border colours.

Every atlas border is a cased line (a black or white core over a casing of the other) rasterised
by :func:`line_coverage`, so a drawn line and a saved borders layer cannot disagree.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.regions import PlaneSides, RegionSet
from langslice.core.pictures.borders import region_contours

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


def _lightness(rgb: np.ndarray) -> np.ndarray:
    """The L of OpenCV's 8-bit Lab of *rgb*, 0 to 255, float64."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB)
    return lab[..., 0].astype(np.float64)


def pick_border_core(rgb: np.ndarray, coverage: np.ndarray) -> str:
    """``black`` for a pale picture, ``white`` for a dark one."""
    if coverage.shape != rgb.shape[:2]:
        coverage = cv2.resize(coverage.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    weights = cv2.dilate(coverage.astype(np.float32), np.ones((5, 5), np.float32))
    total = float(weights.sum())
    if total <= 0:
        return "black"
    lightness = _lightness(rgb[..., :3]) * (100.0 / 255.0)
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
    """``(core, thickness)``: the core colour and a validated thickness (``auto`` from *rgb*)."""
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
    """*base* with a cased line laid on it: casing colour, then core colour, at *alpha*."""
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
    """``(line, casing)`` float32 coverage of *polys*; the casing is :data:`CASING_PX` wider."""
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
    """The cased line laid on *canvas* (uint8, in place) from its coverage, faint if *alpha* < 1.

    Only the pixels a line or its casing covers are blended: a pixel neither covers comes out
    of the blend as it went in, and a line covers a few in a hundred of a picture's pixels.
    """
    rows, cols = np.nonzero((casing != 0) | (line != 0))
    if not len(rows):
        return
    blended = composite_cased(
        canvas[rows, cols].astype(np.float32),
        core,
        casing=casing[rows, cols],
        line=line[rows, cols],
        alpha=alpha,
    )
    canvas[rows, cols] = np.rint(blended).astype(np.uint8)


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

    Each point runs its own frame -> canvas (*scale*, *offset*), minus the zoom crop's *origin*,
    times *factor* (canvas px -> output px). *alpha* below 1 draws both core and casing faint.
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
    """How much of each output pixel the polylines cover, float32 in [0, 1], for *shape*."""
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
    """Smoothed outlines of each highlighted region in atlas-native pixels."""
    polys: list[np.ndarray] = []
    for mask in regions.masks(annotation, sides):
        if mask.any():
            polys.extend(region_contours(mask.astype(np.int32)).get(1, []))
    return polys


def zoom_box(zoom: list[float] | None, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """``[x0, y0, x1, y1]`` canvas fractions as a pixel crop box; else the whole canvas."""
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


LABEL_BORDER_RGB = (255.0, 230.0, 60.0)
LABEL_BORDER_ALPHA = 0.9


def with_borders(image: Image.Image, labels: np.ndarray) -> Image.Image:
    """A copy of *image* with the borders of *labels* (a label image of its size) in yellow: every
    pixel whose right or lower neighbour holds another label."""
    held = np.asarray(labels)
    edge = np.zeros(held.shape, dtype=bool)
    edge[:, :-1] |= held[:, :-1] != held[:, 1:]
    edge[:-1, :] |= held[:-1, :] != held[1:, :]
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    ink = np.asarray(LABEL_BORDER_RGB, dtype=np.float32)
    pixels[edge] = pixels[edge] * (1.0 - LABEL_BORDER_ALPHA) + ink * LABEL_BORDER_ALPHA
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
