"""A section's overlay as a deep-zoom pyramid of tiles, drawn from its placement layers.

The overlay's content (the section under its current registration on the millimetre-true canvas,
:func:`~langslice.core.pictures.canvas.placement_layers`) is cut into tiles at every scale down to
the image file's own pixels, so a slide is never read whole: each tile's pixels are placed through
the overlay's :class:`~langslice.core.pictures.frame.Frame` (the deformation included), read from
the overlay itself while the tile is no finer than it, from the working copy while that is fine
enough, and from the image file's own pyramid level beyond
(:func:`~langslice.core.sections.native.section_pixels`). The atlas borders are the overlay's own
outlines drawn again at each tile's resolution, so they stay sharp at any zoom.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from langslice.core.atlas.tree import structure_table
from langslice.core.geometry.affine import pixel_center_map
from langslice.core.pictures.lines import line_coverage
from langslice.core.sections.native import (
    file_size,
    section_look_gain,
    section_pixels,
    working_look,
)

if TYPE_CHECKING:
    from langslice.core.pictures.canvas import PlacementLayers
    from langslice.core.pictures.frame import Frame
    from langslice.core.sections.images import SectionLook
    from langslice.core.stack.section import SectionRecord
    from langslice.core.workspace import Workspace

__all__ = ["REACH", "Pyramid", "Region", "SectionTiles", "Tile", "TileBox", "TileReach"]


@dataclass(frozen=True)
class TileReach:
    """Where a tile's pixels come from: the overlay itself while a tile pixel spans at least
    *overlay_px* of its pixels, the working copy while it spans at least *working_px* of those,
    the image file below that. *border_px* is the borders' width on a tile, in tile pixels."""

    overlay_px: float = 1.0
    working_px: float = 0.85
    border_px: float = 1.25


REACH = TileReach()


@dataclass(frozen=True)
class Pyramid:
    """A section's overlay as tiles: the overlay's content of *base* ``(width, height)`` pixels,
    enlarged ``2 ** levels_below`` times, is *full_size*, about one image file pixel per pixel at
    its finest; *file_px* is how many file pixels one content pixel spans."""

    base: tuple[int, int]
    full_size: tuple[int, int]
    levels_below: int
    file_px: float


@dataclass(frozen=True)
class TileBox:
    """One tile: *box* ``(x0, y0, x1, y1)`` in the overlay's content pixels, drawn at *size*."""

    box: tuple[float, float, float, float]
    size: tuple[int, int]

    def frame(self, frame: Frame) -> Frame:
        """The tile's :class:`Frame`, cut from the overlay's *frame*."""
        x0, y0, x1, y1 = self.box
        to_box = pixel_center_map(self.size, (x1 - x0, y1 - y0), (x0, y0))
        return frame.resampled(to_box, self.size)

    @property
    def enlarged(self) -> float:
        """Tile pixels per content pixel."""
        return self.size[0] / max(self.box[2] - self.box[0], 1e-9)


@dataclass(frozen=True)
class Tile:
    """A tile's RGB pixels and which of them lie on the section's image."""

    rgb: np.ndarray
    inside: np.ndarray


@dataclass(frozen=True)
class Region:
    """The atlas structure at a place on the overlay."""

    id: int
    name: str
    acronym: str


class SectionTiles:
    """The tiles of one section's overlay *layers* (drawn of *record* in *look* on *ws*), off the
    image on *fill*. It keeps the working copy in *look* once read; it is safe to share between
    threads that do not use *ws* for anything else at the same time."""

    def __init__(
        self,
        ws: Workspace,
        record: SectionRecord,
        layers: PlacementLayers,
        look: SectionLook,
        fill: tuple[int, int, int],
        reach: TileReach = REACH,
    ) -> None:
        self.ws = ws
        self.record = record
        self.layers = layers
        self.look = look
        self.fill = fill
        self.reach = reach
        self.pyramid = _pyramid(ws, record, layers)
        work_w = ws.working_source(record.id)[0].size[0]
        file_w = file_size(ws.image_path(record.id))[0]
        self._working_per_content = self.pyramid.file_px * work_w / file_w
        self._overlay = np.asarray(layers.section.convert("RGB"), dtype=np.uint8)
        self._working: np.ndarray | None = None
        self._gain: np.ndarray | None = None
        self._shrunk: dict[int, np.ndarray] = {}
        self._lock = threading.Lock()

    def pixels(self, tile: TileBox) -> Tile:
        """The section's pixels on *tile* under the overlay's registration, *fill* off the image."""
        if tile.enlarged <= self.reach.overlay_px:
            return self._from_overlay(tile)
        width, height = tile.size
        frame = tile.frame(self.layers.frame)
        cols, rows = np.meshgrid(
            np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
        )
        points = np.stack([cols.ravel(), rows.ravel()], axis=1)
        fractions = frame.to_section(points, self.layers.warp)
        drawn = self._working_look()
        work_h, work_w = drawn.shape[:2]
        x = (fractions[:, 0] * work_w - 0.5).reshape(height, width)
        y = (fractions[:, 1] * work_h - 0.5).reshape(height, width)
        spacing = self._working_per_content / tile.enlarged
        if spacing >= self.reach.working_px:
            rgb, inside = self._from_working(x, y, spacing)
        else:
            gain = self._look_gain()
            found = section_pixels(self.ws, self.record, self.look, x, y, drawn=drawn, prior=gain)
            rgb, inside = found.rgb, found.inside
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[...] = self.fill
        out[inside] = rgb[inside]
        return Tile(out, inside)

    def borders(self, tile: TileBox) -> np.ndarray:
        """The overlay's atlas outlines on *tile* at its resolution: float32 coverage in [0, 1]."""
        frame = tile.frame(self.layers.frame)
        width, height = tile.size
        margin = self.reach.border_px + 2.0
        polys: list[np.ndarray] = []
        for poly in self.layers.lines:
            placed = frame.from_native(np.asarray(poly, dtype=np.float64).reshape(-1, 2))
            low, high = placed.min(axis=0), placed.max(axis=0)
            if high[0] < -margin or high[1] < -margin:
                continue
            if low[0] > width + margin or low[1] > height + margin:
                continue
            polys.append(placed)
        if not polys:
            return np.zeros((height, width), dtype=np.float32)
        return line_coverage((height, width), polys, thickness=self.reach.border_px)

    def region_at(self, point: tuple[float, float]) -> Region | None:
        """The atlas structure under content pixel *point*; None off the atlas."""
        native = self.layers.frame.to_native(np.array([point], dtype=np.float64))[0]
        annotation = self.layers.geometry.annotation
        col, row = round(float(native[0])), round(float(native[1]))
        if not (0 <= row < annotation.shape[0] and 0 <= col < annotation.shape[1]):
            return None
        sid = int(annotation[row, col])
        record = structure_table(self.ws.atlas).get(sid) if sid else None
        if record is None:
            return None
        return Region(sid, str(record["name"]), str(record["acronym"]))

    def _working_look(self) -> np.ndarray:
        """The working copy in the tiles' look, unturned, 8-bit RGB, read once."""
        with self._lock:
            if self._working is None:
                drawn = working_look(self.ws, self.record, self.look)
                self._working = (np.clip(drawn, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            return self._working

    def _look_gain(self) -> np.ndarray:
        """The look's one gain over the whole working copy, so neighbouring file tiles meet."""
        drawn = self._working_look()
        with self._lock:
            if self._gain is None:
                self._gain = section_look_gain(self.ws, self.record, drawn)
            return self._gain

    def _shrunk_working(self, step: int) -> np.ndarray:
        """The working look made *step* times smaller, kept."""
        drawn = self._working_look()
        if step <= 1:
            return drawn
        with self._lock:
            held = self._shrunk.get(step)
            if held is None:
                size = (
                    max(1, round(drawn.shape[1] / step)),
                    max(1, round(drawn.shape[0] / step)),
                )
                held = cv2.resize(drawn, size, interpolation=cv2.INTER_AREA)
                self._shrunk[step] = held
            return held

    def _from_overlay(self, tile: TileBox) -> Tile:
        """A tile no finer than the overlay, resampled from the overlay's own pixels."""
        x0, y0, x1, y1 = tile.box
        step = 2 ** max(0, math.floor(math.log2(1.0 / max(tile.enlarged, 1e-9)) + 1e-6))
        picture = self._overlay
        if step > 1:
            size = (max(1, round(picture.shape[1] / step)), max(1, round(picture.shape[0] / step)))
            picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
            sx, sy = size[0] / self._overlay.shape[1], size[1] / self._overlay.shape[0]
            x0, x1 = (x0 + 0.5) * sx - 0.5, (x1 + 0.5) * sx - 0.5
            y0, y1 = (y0 + 0.5) * sy - 0.5, (y1 + 0.5) * sy - 0.5
        to_box = pixel_center_map(tile.size, (x1 - x0, y1 - y0), (x0, y0))
        rgb = cv2.warpAffine(
            picture,
            to_box[:2],
            tile.size,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=self.fill,
        )
        return Tile(rgb, np.ones(rgb.shape[:2], dtype=bool))

    def _from_working(
        self, x: np.ndarray, y: np.ndarray, spacing: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The working look at working points ``(x, y)``, read from a copy shrunk to *spacing*."""
        drawn = self._working_look()
        height, width = drawn.shape[:2]
        inside = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)
        step = 2 ** max(0, math.floor(math.log2(max(spacing, 1.0)) + 1e-6))
        picture = self._shrunk_working(step)
        sx, sy = picture.shape[1] / width, picture.shape[0] / height
        mx = ((x + 0.5) * sx - 0.5).astype(np.float32)
        my = ((y + 0.5) * sy - 0.5).astype(np.float32)
        rgb = cv2.remap(picture, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return rgb, inside


def _pyramid(ws: Workspace, record: SectionRecord, layers: PlacementLayers) -> Pyramid:
    """The pyramid of *record*'s overlay *layers*: deep enough to show every pixel of its file."""
    width, height = layers.frame.size
    centre = np.array([[width / 2.0, height / 2.0]])
    corners = layers.frame.to_section(
        np.concatenate([centre, centre + [[1.0, 0.0]], centre + [[0.0, 1.0]]])
    )
    file_w, file_h = file_size(ws.image_path(record.id))
    steps = (corners[1:] - corners[0]) * np.array([file_w, file_h], dtype=np.float64)
    file_px = float(np.max(np.hypot(steps[:, 0], steps[:, 1])))
    below = max(0, math.ceil(math.log2(max(file_px, 1.0)) - 1e-6))
    scale = 2**below
    return Pyramid((width, height), (width * scale, height * scale), below, file_px)
