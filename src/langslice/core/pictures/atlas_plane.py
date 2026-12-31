"""Atlas sections for the toolbox, rendered at a plane's cutting angles."""

from __future__ import annotations

import logging
import threading
from dataclasses import replace

import numpy as np
from PIL import Image

from langslice.core.atlas.images import image_peak
from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes, SlicePlane
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import resize_long_edge
from langslice.core.pictures.frame import Rendered, atlas_frame
from langslice.core.sections.reading import mask_box
from langslice.core.stack.section import Angles
from langslice.core.stack.stack import Stack, plane_angles
from langslice.core.workspace import Workspace
from langslice.runtime.machine import memory_scaled

logger = logging.getLogger(__name__)


PLANE_CACHE_BASE = 128
_plane_lock = threading.Lock()


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize array to uint8 [0, 255]."""
    if arr.size == 0:
        return arr.astype(np.uint8)

    arr_float = arr.astype(np.float32, copy=False)
    max_val = float(np.max(arr_float))
    if max_val <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr_float / max_val) * 255.0, 0, 255).astype(np.uint8)


EMPTY_PLANE_PEAK_FRACTION = 1e-5
"""When a resliced template plane is drawn black.

The picture is stretched to the plane's own brightest value, so a plane
that holds nothing must not be stretched: the spline leaves rounding
noise there, and a plane a millionth of a voxel off an empty voxel plane
picks up a millionth of its neighbour. Either would show at full
brightness. A plane whose linear reslice stays at or below this fraction of
the template's brightest voxel is empty: that is far below one grey level of
the brightest plane, and far above both kinds of leftover.
"""


def template_picture(planes: AtlasPlanes) -> Image.Image:
    """The template on one plane as a grayscale PIL image, stretched to its own brightest value.

    A plane on a voxel plane is read off the grid; any other is resliced with a cubic spline and is
    black where it holds nothing (:data:`EMPTY_PLANE_PEAK_FRACTION`).
    """
    values = planes.sample("template", order=3)
    touched = float(planes.sample("template", order=1).max(initial=0.0))
    if touched <= EMPTY_PLANE_PEAK_FRACTION * image_peak(planes.atlas, "template"):
        values = np.zeros_like(values)
    return Image.fromarray(_normalize_to_uint8(values), mode="L")


def brain_mask(planes: AtlasPlanes, target_size: tuple[int, int]) -> np.ndarray:
    """Binary tissue silhouette of the atlas on one plane at *target_size* (annotated 255)."""
    mask = (planes.sample(ANNOTATION) != 0).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L").resize(
        target_size, resample=Image.Resampling.NEAREST
    )
    return np.asarray(mask_img, dtype=np.uint8)


def atlas_mask(
    ctx: Workspace,
    state: Stack,
    position_mm: float,
    size: tuple[int, int],
    *,
    angles: Angles | None = None,
) -> np.ndarray:
    """Binary tissue silhouette of the atlas section, at the plane's angles."""
    pitch, yaw = plane_angles(state, angles)
    return brain_mask(AtlasPlanes.at(ctx.atlas, state.plane, position_mm, pitch, yaw), size)


def atlas_plane(
    ctx: Workspace,
    state: Stack,
    position_mm: float,
    *,
    frame: bool = False,
    angles: Angles | None = None,
) -> Rendered:
    """The atlas template section at *position_mm*, at the plane's angles, with the map from its
    pixels to the native plane's.

    *frame* crops to the brain silhouette plus a margin, taken from the annotation (reference
    volumes carry faint background noise). The image is the caller's own copy.
    """
    pitch, yaw = plane_angles(state, angles)
    key = (float(position_mm), str(state.plane), float(pitch), float(yaw), bool(frame))
    cache = ctx.plane_cache
    with _plane_lock:
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
    if hit is not None:
        return replace(hit, image=hit.image.copy())
    image = template_picture(AtlasPlanes.at(ctx.atlas, state.plane, position_mm, pitch, yaw))
    plane = Rendered(
        image, atlas_frame(state.plane, SlicePlane(float(position_mm), pitch, yaw), image.size)
    )
    if frame:
        try:
            mask = atlas_mask(ctx, state, position_mm, image.size, angles=(pitch, yaw))
        except IMAGE_FAILURES as exc:
            logger.warning("atlas at %.3f mm: no root mask to frame it by (%s)", position_mm, exc)
        else:
            box = mask_box(image.size, mask > 0)
            if box:
                plane = plane.cropped(image.crop(box), box)
    with _plane_lock:
        cache[key] = plane
        while len(cache) > memory_scaled(PLANE_CACHE_BASE):
            cache.popitem(last=False)
    return replace(plane, image=plane.image.copy())


def atlas_section(
    ctx: Workspace,
    state: Stack,
    position_mm: float,
    *,
    frame: bool = False,
    angles: Angles | None = None,
) -> Image.Image:
    """The image of :func:`atlas_plane`, the caller's own copy."""
    return atlas_plane(ctx, state, position_mm, frame=frame, angles=angles).image


def atlas_sized(picture: Image.Image, long_edge: int) -> Image.Image:
    """*picture* shrunk to at most *long_edge*, never upsampled; the same object when unchanged."""
    if max(picture.size) <= int(long_edge):
        return picture
    return resize_long_edge(picture, int(long_edge))


def resized(picture: Image.Image, factor: float) -> Image.Image:
    """*picture* scaled by *factor* on both axes (the same object at 1)."""
    if abs(factor - 1.0) < 1e-6:
        return picture
    size = (max(1, round(picture.width * factor)), max(1, round(picture.height * factor)))
    if size == picture.size:
        return picture
    resample = Image.Resampling.LANCZOS if factor < 1.0 else Image.Resampling.BILINEAR
    return picture.resize(size, resample)
