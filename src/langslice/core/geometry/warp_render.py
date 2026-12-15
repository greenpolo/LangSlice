"""A section's deformation applied: its composed map, drawn on a section image."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.borders import (
    supersampled_positions,
)
from langslice.core.geometry.fields import remap_field
from langslice.core.stack.deformable_record import DeformableRecord


def composed_native_grid(
    record: DeformableRecord,
    supersample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Native atlas-plane (x, y) of every supersampled section position, float32.

    The residual field is sampled at fine pixel centre (i, j), section position
    ((i - (s-1)/2)/s, ...), bilinearly; the inverse linear placement then maps
    the displaced position to the native plane.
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


def warp_section_image(image: Image.Image, record: DeformableRecord) -> Image.Image:
    """The section resampled into its placed-atlas frame by the residual warp.

    *image* is the section on the record's frame at any size. Pixel q of the
    result shows section point ``q + inverse_field(q)``, so drawing the result
    under the LINEAR placement shows the full registration.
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
    """The section points that :func:`warp_section_image` shows at points ``(x,
    y)`` of its result for a render of *size*: ``q + inverse_field(q)`` (pixels
    of that render, centres at integers).
    """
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
