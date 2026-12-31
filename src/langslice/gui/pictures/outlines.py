"""A section's atlas borders as vector rings over its deep-zoom pyramid, as the run viewer
draws them.

The Review tab's pyramid (:mod:`.tiles`) shows the section on the overlay's millimetre-true canvas,
where the atlas plane is placed by one affine (``Frame.from_native``) and the section's warp is in
its pixels. So the borders are the atlas plane's own region outlines, traced as every other
LangSlice picture traces them (:func:`~langslice.core.pictures.borders.region_contours`), one set
per detail level, and carried to the pyramid's full-size pixels by that affine: the rings, detail
levels and region table of a run viewer zip's ``borders.json`` and ``run.json``, with one layer,
``final``, and no hemisphere rings (the canvas does not say which side is left).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.detail import RING_UNIT_PX, at_depth, detail_levels, region_table
from langslice.core.atlas.ontology import ontology_of
from langslice.core.pictures.borders import region_contours

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.core.pictures.tiles import SectionTiles


@dataclass(frozen=True)
class OverlayLayer:
    """The one layer the window draws: its key and label in the run viewer's terms, and the
    smallest piece of a region it outlines, in atlas voxels."""

    key: str = "final"
    label: str = "Registration"
    min_area_voxels: float = 2.0


OVERLAY_LAYER = OverlayLayer()


def _rings(polys: list[np.ndarray], to_full: np.ndarray) -> list[list[int]]:
    """Native plane polygons as rings of whole ``RING_UNIT_PX`` steps in full-size pixels."""
    rings: list[list[int]] = []
    for poly in polys:
        placed = np.c_[poly, np.ones(len(poly))] @ to_full.T
        steps = np.round(placed[:, :2] / RING_UNIT_PX).astype(np.int64)
        steps[1:] = np.diff(steps, axis=0)
        rings.append([int(value) for value in steps.ravel()])
    return rings


def overlay_outlines(atlas: BrainAtlas, tiles: SectionTiles) -> dict[str, Any]:
    """The rings of *tiles*' section in full-size pyramid pixels: ``unit``, ``levels`` (the
    detail levels), ``layers`` (the layers' labels), ``borders`` (``{"layers": {"final": [...]},
    "left": {}}`` as a zip's ``borders.json`` holds them) and ``regions`` (every region drawn
    and every region above it, as ``run.json`` lists them)."""
    plane = np.asarray(tiles.layers.geometry.annotation)
    origin = tiles.layers.frame.from_native(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    along_x, along_y = origin[1] - origin[0], origin[2] - origin[0]
    enlarged = float(2**tiles.pyramid.levels_below)
    to_full = np.array(
        [
            [along_x[0], along_y[0], origin[0][0] + 0.5],
            [along_x[1], along_y[1], origin[0][1] + 0.5],
            [0.0, 0.0, 1.0],
        ]
    )
    to_full[:2] *= enlarged
    ontology = ontology_of(atlas)
    levels = detail_levels(ontology)
    present, inverse = np.unique(plane, return_inverse=True)
    inverse = inverse.reshape(plane.shape)
    drawn: set[int] = set()
    traced: list[list[list[object]]] = []
    for level in levels:
        mapped = np.array([at_depth(ontology, int(sid), level.depth) for sid in present])
        contours = region_contours(
            mapped[inverse].astype(np.int64), min_area_px=OVERLAY_LAYER.min_area_voxels
        )
        regions: list[list[object]] = []
        for sid, polys in sorted(contours.items()):
            regions.append([sid, _rings(polys, to_full)])
            drawn.add(sid)
        traced.append(regions)
    layer = OVERLAY_LAYER
    return {
        "unit": RING_UNIT_PX,
        "levels": [
            {"key": level.key, "label": level.label, "depth": level.depth} for level in levels
        ],
        "layers": [{"key": layer.key, "label": layer.label}],
        "borders": {"layers": {layer.key: traced}, "left": {}},
        "regions": region_table(ontology, drawn),
    }
