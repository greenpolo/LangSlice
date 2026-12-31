"""A deformation's fields: sampled, composed and read for drawing.

A field is ``(rows, cols, 2)`` ``(dx, dy)`` millimetres on a section grid (pixel ``(x, y)`` at
``(x, y) * mm_per_px``): the forward field carries a section point to the placed atlas, the
inverse field a placed-atlas point back to the section.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import KDTree

from langslice.core.geometry.triangulation import PiecewiseAffine


class Warp(Protocol):
    """A deformation on a section grid: its two fields, their spacing and the grid's size."""

    @property
    def field_mm(self) -> np.ndarray: ...
    @property
    def inverse_field_mm(self) -> np.ndarray: ...
    @property
    def mm_per_px(self) -> float: ...
    @property
    def section_size(self) -> tuple[int, int]: ...


_map_coordinates = cast("Callable[..., np.ndarray]", ndimage.map_coordinates)


@dataclass(frozen=True)
class BeyondGrid:
    """How a placed point outside the section grid finds the section point a warp carries there.

    The stored inverse field covers the section grid only, so a piece the warp moves past the
    grid's edge has no inverse there. Its source is found from the forward field instead: the
    nearest forward target among section points ``sampled`` at most per side starts a fixed-point
    search ``p = q - forward(p)`` of ``iterations`` steps, and a source whose forward image lands
    more than ``tolerance_px`` from the point, or that falls off the grid, is no tissue's.
    ``nowhere`` is the coordinate such a point gets: far off any render, so every reader treats it
    as outside the section.
    """

    sampled: int = 256
    iterations: int = 30
    tolerance_px: float = 0.5
    nowhere: float = -1.0e9


BEYOND_GRID = BeyondGrid()

REMAP_ROW = 1024
"""Points per row when scattered points are read through OpenCV, whose maps must stay under
32767 on a side."""


def _resized(field_mm: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A field bilinearly resized to *size* ``(width, height)``, float32."""
    if tuple(field_mm.shape[1::-1]) == tuple(size):
        return field_mm.astype(np.float32)
    return np.stack(
        [
            cv2.resize(
                np.ascontiguousarray(field_mm[..., k], dtype=np.float32),
                size,
                interpolation=cv2.INTER_LINEAR,
            )
            for k in range(2)
        ],
        axis=-1,
    )


def mesh_fields(
    mesh: PiecewiseAffine, section_size: tuple[int, int], mm_per_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """A triangle mesh's forward field (section to placed atlas; NaN outside the mesh) and
    inverse at every section pixel centre, float64 millimetres."""
    xx, yy = _pixel_centres(section_size)
    points = np.stack([xx, yy], -1)
    return (mesh.map(points) - points) * mm_per_px, (mesh.inverse(points) - points) * mm_per_px


def sample_field(field_mm: np.ndarray, coordinates_px: np.ndarray) -> np.ndarray:
    """A field read bilinearly at pixel ``(x, y)`` positions ``(..., 2)`` of its own grid (the
    nearest edge value beyond the edge), float32."""
    rows, cols = coordinates_px[..., 1], coordinates_px[..., 0]
    channels = [
        _map_coordinates(field_mm[..., k], [rows, cols], order=1, mode="nearest") for k in range(2)
    ]
    return np.stack(channels, axis=-1).astype(np.float32)


def compose_forward(step_mm: np.ndarray, previous_mm: np.ndarray, mm_per_px: float) -> np.ndarray:
    """A step's forward field composed onto the record it was fitted on: section point p goes to
    p + w(p), then on by the previous field there."""
    height, width, _ = cast("tuple[int, int, int]", step_mm.shape)
    xx, yy = _pixel_centres((width, height))
    moved = np.stack([xx + step_mm[..., 0] / mm_per_px, yy + step_mm[..., 1] / mm_per_px], -1)
    return step_mm + sample_field(previous_mm, moved)


def compose_inverse(
    step_inverse_mm: np.ndarray,
    previous_inverse_mm: np.ndarray,
    mm_per_px: float,
) -> np.ndarray:
    """A step's inverse field composed after the previous record's inverse: placed point q goes
    to q + v_prev(q), then on by the step's inverse there."""
    height, width, _ = cast("tuple[int, int, int]", step_inverse_mm.shape)
    xx, yy = _pixel_centres((width, height))
    back = np.stack(
        [
            xx + previous_inverse_mm[..., 0] / mm_per_px,
            yy + previous_inverse_mm[..., 1] / mm_per_px,
        ],
        axis=-1,
    )
    return previous_inverse_mm + sample_field(step_inverse_mm, back)


def remap_field(
    field_mm: np.ndarray, map_x: np.ndarray, map_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A field's ``x`` and ``y`` components read at pixel ``map_x``, ``map_y`` (float32 arrays of
    one shape; the nearest edge value beyond the edge), float32: :func:`cv2.remap`, bilinear, the
    arithmetic the pictures use."""
    dx, dy = (
        cv2.remap(
            np.ascontiguousarray(field_mm[..., axis], dtype=np.float32),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        for axis in range(2)
    )
    return dx, dy


def warp_section_image(
    image: Image.Image,
    record: Warp,
    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """The section resampled into its placed-atlas frame by the record's residual warp: pixel q
    of the result shows section point ``q + inverse_field(q)``, so the result drawn under the
    linear placement shows the full registration. *image* is the section on the record's frame
    at any size. *padding* ``(left, top, right, bottom)`` widens the result past the section's
    edges (:func:`warp_padding` says how far the warp carries tissue), its pixel ``(left, top)``
    being the section's ``(0, 0)``; a pixel no tissue reaches there is *fill*."""
    width, height = image.size
    left, top, right, bottom = (int(v) for v in padding)
    yy, xx = np.indices((height + top + bottom, width + left + right), dtype=np.float64)
    sx, sy = warp_source_points(record, (width, height), xx - left, yy - top)
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = cv2.remap(
        pixels,
        sx.astype(np.float32),
        sy.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    out[sx == BEYOND_GRID.nowhere] = fill
    return Image.fromarray(out)


def warp_source_points(
    record: Warp,
    size: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The section points :func:`warp_section_image` shows at points ``(x, y)`` of its result
    for a render of *size*: ``q + inverse_field(q)`` on the section grid (pixels of that render,
    centres at integers). Beyond the grid, where the stored inverse does not reach, the forward
    field is inverted there (:class:`BeyondGrid`), so tissue the warp moves past the grid's edge
    is found; a point no tissue reaches comes back at ``BEYOND_GRID.nowhere``."""
    inverse, mm = _inverse_pixels(record, size)
    qx = np.asarray(x, dtype=np.float64)
    qy = np.asarray(y, dtype=np.float64)
    dx, dy = _field_at(inverse, qx, qy)
    sx, sy = qx + dx / mm, qy + dy / mm
    width, height = size
    beyond = (qx < -0.5) | (qx > width - 0.5) | (qy < -0.5) | (qy > height - 0.5)
    if beyond.any():
        sx[beyond], sy[beyond] = _sources_beyond(record, size, mm, qx[beyond], qy[beyond])
    return sx, sy


def warp_padding(record: Warp, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """``(left, top, right, bottom)``: how many pixels past each edge of a render of *size* the
    record's warp carries section points."""
    forward = _resized(record.field_mm, size)
    _inverse, mm = _inverse_pixels(record, size)
    xx, yy = _pixel_centres(size)
    tx = xx + forward[..., 0] / mm
    ty = yy + forward[..., 1] / mm
    if not (np.isfinite(tx).any() and np.isfinite(ty).any()):
        return (0, 0, 0, 0)
    width, height = size
    return (
        int(np.ceil(max(0.0, -0.5 - float(np.nanmin(tx))))),
        int(np.ceil(max(0.0, -0.5 - float(np.nanmin(ty))))),
        int(np.ceil(max(0.0, float(np.nanmax(tx)) - width + 0.5))),
        int(np.ceil(max(0.0, float(np.nanmax(ty)) - height + 0.5))),
    )


def _sources_beyond(
    record: Warp,
    size: tuple[int, int],
    mm: float,
    qx: np.ndarray,
    qy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The section points whose forward image is ``(qx, qy)``, points off the section grid."""
    forward = _resized(record.field_mm, size)
    width, height = size
    stride = max(1, int(np.ceil(max(width, height) / BEYOND_GRID.sampled)))
    xx, yy = _pixel_centres(size)
    px, py = xx[::stride, ::stride].ravel(), yy[::stride, ::stride].ravel()
    step = forward[::stride, ::stride].reshape(-1, 2) / mm
    targets = np.stack([px + step[:, 0], py + step[:, 1]], axis=1)
    known = np.isfinite(targets).all(axis=1)
    if not known.any():
        return np.full_like(qx, BEYOND_GRID.nowhere), np.full_like(qy, BEYOND_GRID.nowhere)
    _distance, nearest = KDTree(targets[known]).query(np.stack([qx, qy], axis=1))
    sx = px[known][nearest].astype(np.float64)
    sy = py[known][nearest].astype(np.float64)
    for _ in range(BEYOND_GRID.iterations):
        fx, fy = _field_at(forward, sx, sy)
        sx, sy = qx - fx / mm, qy - fy / mm
    fx, fy = _field_at(forward, sx, sy)
    miss = np.hypot(sx + fx / mm - qx, sy + fy / mm - qy)
    on_grid = (sx >= -0.5) & (sx <= width - 0.5) & (sy >= -0.5) & (sy <= height - 0.5)
    found = on_grid & (miss <= BEYOND_GRID.tolerance_px)
    return (
        np.where(found, sx, BEYOND_GRID.nowhere),
        np.where(found, sy, BEYOND_GRID.nowhere),
    )


def _field_at(field_mm: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """*field_mm* read at the points ``(x, y)`` (any shape), as :func:`remap_field` reads it,
    in rows of :data:`REMAP_ROW` points (OpenCV maps stay under its size limit)."""
    shape = np.shape(x)
    count = int(np.size(x))
    rows = max(1, -(-count // REMAP_ROW))
    held = np.zeros((2, rows * REMAP_ROW), dtype=np.float32)
    held[0, :count] = np.ravel(x)
    held[1, :count] = np.ravel(y)
    dx, dy = remap_field(
        field_mm, held[0].reshape(rows, REMAP_ROW), held[1].reshape(rows, REMAP_ROW)
    )
    return (
        dx.ravel()[:count].astype(np.float64).reshape(shape),
        dy.ravel()[:count].astype(np.float64).reshape(shape),
    )


def _inverse_pixels(record: Warp, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """``(the inverse field resized to *size*, mm per pixel of that size)``."""
    width, _height = size
    mm = record.mm_per_px * record.section_size[0] / float(width)
    return _resized(record.inverse_field_mm, size), mm


def _pixel_centres(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The ``x`` and ``y`` of every pixel centre of a grid of *size* ``(width, height)``."""
    width, height = size
    pixels = np.indices((height, width), dtype=np.float64)
    return pixels[1, ...], pixels[0, ...]
