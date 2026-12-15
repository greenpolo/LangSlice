"""A section's deformation applied: its composed map, its record on a picture's grid.

:func:`composed_native_grid` gives the native atlas-plane position of every
(supersampled) section position through the whole map, the linear placement
composed with the residual field; :func:`resampled_record` puts a record on a
resized or cropped section grid, for drawing at picture size;
:func:`warp_section_image` resamples the section into its placed-atlas frame
by the residual warp, and :func:`warp_source_points` gives the section points
it shows.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.borders import (
    supersampled_positions,
)
from langslice.core.fits.deformable.fields import remap_field
from langslice.core.fits.deformable.record import DeformableRecord
from langslice.core.geometry.placement import Placement


def composed_native_grid(
    record: DeformableRecord,
    supersample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Native atlas-plane (x, y) of every supersampled section position, float32.

    Fine pixel centre (i, j) sits at section position ((i - (s-1)/2)/s, ...);
    the residual field is sampled there bilinearly, then the inverse linear
    placement maps the displaced position to the native plane (the order of
    ``core.maps.section_maps.warp_transform``).
    """
    map_x, map_y = supersampled_positions(record.section_size, supersample)
    scale = 1.0 / record.mm_per_px
    dx, dy = remap_field(record.field_mm, map_x, map_y)
    px = map_x + dx * scale
    py = map_y + dy * scale
    inverse = record.placement.pixels_to_plane(record.mm_per_px)
    nx = (inverse[0, 0] * px + inverse[0, 1] * py + inverse[0, 2]).astype(np.float32)
    ny = (inverse[1, 0] * px + inverse[1, 1] * py + inverse[1, 2]).astype(np.float32)
    return nx, ny


def resampled_record(
    record: DeformableRecord,
    size: tuple[int, int],
    box: tuple[int, int, int, int] | None = None,
) -> DeformableRecord:
    """The same deformation on a resized (and optionally cropped) section grid.

    For drawing at picture size: the field is in millimetres, so it is only
    resampled; the placement is carried onto the new pixel centres (its
    section millimetres measured from the new grid's pixel 0) and the
    footprint mask resized. *box* (x0, y0, x1, y1 on the resized grid) crops.
    Only what drawing reads is carried: no inverse, labels or parent.
    """
    from dataclasses import replace

    from langslice.core.geometry.affine import pixel_center_map

    width, height = record.section_size
    field = np.stack(
        [
            cv2.resize(
                np.ascontiguousarray(record.field_mm[..., k], dtype=np.float32),
                size,
                interpolation=cv2.INTER_LINEAR,
            )
            for k in range(2)
        ],
        axis=-1,
    )
    footprint = (
        cv2.resize(record.footprint.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    )
    to_plane = record.placement.pixels_to_plane(record.mm_per_px) @ np.linalg.inv(
        pixel_center_map((width, height), size)
    )
    mm = record.mm_per_px * width / float(size[0])
    if box is not None:
        x0, y0, x1, y1 = box
        field, footprint = field[y0:y1, x0:x1], footprint[y0:y1, x0:x1]
        to_plane = to_plane @ np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
        size = (x1 - x0, y1 - y0)
    held = record.placement
    return replace(
        record,
        placement=Placement.on_pixels(held.slicing_plane, held.plane, to_plane, mm),
        mm_per_px=mm,
        section_size=size,
        field_mm=field,
        inverse_field_mm=None,
        labels=np.zeros(footprint.shape, dtype=record.labels.dtype),
        footprint=footprint,
        parent=None,
        stored_step=None,
    )


def warp_section_image(image: Image.Image, record: DeformableRecord) -> Image.Image:
    """The section resampled into its placed-atlas frame by the residual warp.

    *image* is the section on the record's frame at any size (the same
    oriented render the fit grid is a resize of). Pixel q of the
    result shows section point ``q + inverse_field(q)``, so drawing the result
    under the LINEAR placement shows the full registration: the placement's
    atlas lines then fall where the warp put them on the tissue.
    """
    width, height = image.size
    inverse, mm = _inverse_pixels(record, (width, height))
    yy, xx = np.indices((height, width), dtype=np.float32)
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = cv2.remap(
        pixels,
        xx + inverse[..., 0] / mm,
        yy + inverse[..., 1] / mm,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(out)


def warp_source_points(
    record: DeformableRecord,
    size: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The section points that :func:`warp_section_image` shows at points
    ``(x, y)`` of its result for a render of *size*: ``q + inverse_field(q)``
    (pixels of that render, centres at integers), the field read between its
    samples as the image's warp reads it."""
    inverse, mm = _inverse_pixels(record, size)
    mx = np.asarray(x, dtype=np.float32)
    my = np.asarray(y, dtype=np.float32)
    dx, dy = remap_field(inverse, mx, my)
    return (
        np.asarray(x, dtype=np.float64) + dx / mm,
        np.asarray(y, dtype=np.float64) + dy / mm,
    )


def _inverse_pixels(record: DeformableRecord, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """``(inverse field resized to *size*, mm per pixel of that size)``."""
    if record.inverse_field_mm is None:
        raise ValueError("A record resampled for drawing has no inverse field")
    width, height = size
    mm = record.mm_per_px * record.section_size[0] / float(width)

    def resized(field: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                cv2.resize(
                    np.ascontiguousarray(field[..., k], dtype=np.float32),
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
                for k in range(2)
            ],
            axis=-1,
        )

    return resized(record.inverse_field_mm), mm
