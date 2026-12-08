"""A placed atlas plane as an SVG document, and an edited one read back.

:func:`plane_svg` writes the plane's regions as one closed path per outline,
in the canvas's pixel coordinates, nested in groups that follow the atlas
ontology. Every path is absolute ``M``/``L`` points and ``Z`` only, so a
reader (an agent, an image model) that moves a point keeps the point's place
in its path, and :func:`moved_points` reads each moved point and where it came
from: a landmark pair. :func:`svg_paths` parses such a document,
:func:`paths_mask` draws its outlines for a picture or a score.
"""

from __future__ import annotations

import re
from typing import Any
from xml.sax.saxutils import quoteattr

import cv2
import numpy as np

from langslice.core.atlas.borders import region_contours
from langslice.core.atlas.tree import path as id_path
from langslice.core.atlas.tree import structure_table

Paths = dict[str, np.ndarray]

_PATH = re.compile(r"<path\b([^>]*)>", re.IGNORECASE | re.DOTALL)
_ATTRIBUTE = re.compile(r"([\w:-]+)\s*=\s*(\"[^\"]*\"|'[^']*')", re.DOTALL)
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _acronym(table: dict[int, Any], sid: int) -> str:
    record = table.get(sid)
    return str(record["acronym"]) if record is not None else str(sid)


def plane_svg(
    labels: np.ndarray,
    atlas: Any,
    atlas_to_canvas: np.ndarray,
    canvas_size: tuple[int, int],
    *,
    tolerance_px: float = 1.5,
    min_area_px: float = 24.0,
) -> str:
    """Write a placed atlas plane's regions as an SVG document.

    Parameters
    ----------
    labels
        The native plane's region map (already at the depth to show).
    atlas
        The atlas, for each region's acronym and its place in the ontology.
    atlas_to_canvas
        3x3 from native plane pixel centres to canvas pixel centres.
    canvas_size
        ``(width, height)`` of the canvas; the document's ``viewBox``.
    tolerance_px
        How far, in canvas pixels, a simplified outline may leave the true
        one (Douglas-Peucker): fewer points for a reader to move.
    min_area_px
        Outlines smaller than this many native pixels are left out.

    Returns
    -------
    str
        The document. Each path's ``id`` is the region's acronym, a dash and
        the outline's number (``CA1-0``); a hole of a region is an outline of
        its own.
    """
    table = structure_table(atlas)
    matrix = np.asarray(atlas_to_canvas, dtype=np.float64)
    tree: dict[str, Any] = {}
    for sid, polygons in sorted(region_contours(labels, min_area_px=min_area_px).items()):
        record = table.get(sid)
        ancestors = [_acronym(table, a) for a in id_path(record)[:-1]] if record is not None else []
        node = tree
        for name in ancestors:
            node = node.setdefault(name, {})
        shown = []
        for polygon in polygons:
            placed = (polygon + 0.5) @ matrix[:2, :2].T + matrix[:2, 2] - 0.5
            simple = cv2.approxPolyDP(
                placed.astype(np.float32).reshape(-1, 1, 2), tolerance_px, True
            )
            if len(simple) >= 3:
                shown.append(simple.reshape(-1, 2))
        if shown:
            node.setdefault("", []).append((_acronym(table, sid), shown))

    lines: list[str] = []

    def write(node: dict[str, Any], indent: int) -> None:
        pad = "  " * indent
        for acronym, outlines in node.get("", []):
            for number, points in enumerate(outlines):
                d = " ".join(
                    f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(points)
                )
                lines.append(f'{pad}<path id={quoteattr(f"{acronym}-{number}")} d="{d} Z"/>')
        for name, child in node.items():
            if name == "":
                continue
            lines.append(f"{pad}<g id={quoteattr('group-' + name)}>")
            write(child, indent + 1)
            lines.append(f"{pad}</g>")

    write(tree, 1)
    width, height = canvas_size
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" fill="none" stroke="#ffff00" stroke-width="2">'
    )
    return "\n".join([head, *lines, "</svg>"]) + "\n"


def svg_paths(svg: str) -> Paths:
    """Read the outlines of a document :func:`plane_svg` wrote, or an edit of one.

    Parameters
    ----------
    svg
        The document's text (text around it, a code fence say, is ignored).

    Returns
    -------
    dict
        Each path's ``id`` and its points, ``(N, 2)`` x, y. A path without an
        id, or whose ``d`` is not whole pairs of numbers, is left out.
    """
    found: Paths = {}
    for match in _PATH.finditer(svg):
        attributes = {name: value[1:-1] for name, value in _ATTRIBUTE.findall(match.group(1))}
        name, d = attributes.get("id"), attributes.get("d")
        if not name or not d:
            continue
        numbers = [float(n) for n in _NUMBER.findall(d)]
        if len(numbers) < 6 or len(numbers) % 2:
            continue
        found[name] = np.array(numbers, dtype=np.float64).reshape(-1, 2)
    return found


def moved_points(
    before: Paths, after: Paths, *, least_px: float = 0.75
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Read the landmark pairs an edit of a plane's document holds.

    Parameters
    ----------
    before
        The paths as written.
    after
        The paths as edited.
    least_px
        A point that moved less than this is not a pair.

    Returns
    -------
    tuple
        ``(source, target, counts)``: where each moved point was and where it
        is, ``(N, 2)`` each, and how the paths fared: ``kept`` (same id, same
        number of points), ``resampled`` (same id, another number of points:
        no pair can be read), ``missing`` and ``added``.
    """
    source: list[np.ndarray] = []
    target: list[np.ndarray] = []
    counts = {"kept": 0, "resampled": 0, "missing": 0, "added": 0}
    for name, points in before.items():
        edited = after.get(name)
        if edited is None:
            counts["missing"] += 1
        elif edited.shape != points.shape:
            counts["resampled"] += 1
        else:
            counts["kept"] += 1
            moved = np.hypot(*(edited - points).T) >= least_px
            source.append(points[moved])
            target.append(edited[moved])
    counts["added"] = sum(1 for name in after if name not in before)
    empty = np.zeros((0, 2))
    return (
        np.concatenate(source) if source else empty,
        np.concatenate(target) if target else empty,
        counts,
    )


def paths_mask(paths: Paths, canvas_size: tuple[int, int]) -> np.ndarray:
    """Draw every outline one pixel wide.

    Parameters
    ----------
    paths
        The outlines (:func:`svg_paths`).
    canvas_size
        ``(width, height)``.

    Returns
    -------
    numpy.ndarray
        Bool, ``(height, width)``.
    """
    width, height = canvas_size
    mask = np.zeros((height, width), dtype=np.uint8)
    polygons = [np.rint(points).astype(np.int32).reshape(-1, 1, 2) for points in paths.values()]
    cv2.polylines(mask, polygons, True, 1, 1)
    return mask.astype(bool)
