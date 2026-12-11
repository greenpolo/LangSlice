"""Atlas sections for the toolbox, rendered at a plane's cutting angles.

:func:`template_picture` and :func:`brain_mask` draw one plane
(:class:`langslice.core.atlas.planes.AtlasPlanes`) as a picture and as a
silhouette. One entry point for a job, :func:`atlas_section`, so the sections
the agent looks at, the sections a fit is measured against and the sections a
preview overlays are the
same pixels. A plane with angles 0/0 at a position on a voxel plane is that
voxel plane; any other is resampled
(:class:`langslice.core.atlas.load.VoxelPlaneRule`). *angles* is the ``(pitch, yaw)`` to
draw at: a section's own (``Section.angles``) for a picture of that section,
``Stack.view_angles`` for one without a section; None reads
``Stack.stack_angles``, which refuses a stack whose sections differ
(:class:`langslice.core.stack.section.MixedAngles`).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.sampling import ANNOTATION, image_peak
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import resize_long_edge
from langslice.core.geometry.pixel_frames import Rendered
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


@dataclass(frozen=True)
class EmptyPlaneRule:
    """When a resliced template plane is drawn black.

    The picture is stretched to the plane's own brightest value, so a plane
    that holds nothing must not be stretched: the spline leaves rounding
    noise there, and a plane a millionth of a voxel off an empty voxel plane
    picks up a millionth of its neighbour. Either would show at full
    brightness. A plane whose linear reslice stays at or below
    ``peak_fraction`` of the template's brightest voxel is empty: that is
    far below one grey level of the brightest plane, and far above both
    kinds of leftover.
    """

    peak_fraction: float = 1e-5


EMPTY_PLANE_RULE = EmptyPlaneRule()


def template_picture(planes: AtlasPlanes) -> Image.Image:
    """The template on one plane as a grayscale PIL image, stretched to its
    own brightest value.

    A plane on a voxel plane is read off the grid; any other is resliced with
    a cubic spline (:class:`langslice.core.atlas.load.VoxelPlaneRule`) and is
    black where it holds nothing (:class:`EmptyPlaneRule`), as the empty
    voxel planes around it are.
    """
    values = planes.sample("template", order=3)
    touched = float(planes.sample("template", order=1).max(initial=0.0))
    if touched <= EMPTY_PLANE_RULE.peak_fraction * image_peak(planes.atlas, "template"):
        values = np.zeros_like(values)
    return Image.fromarray(_normalize_to_uint8(values), mode="L")


def brain_mask(planes: AtlasPlanes, target_size: tuple[int, int]) -> np.ndarray:
    """Binary tissue silhouette of the atlas on one plane, at *target_size*
    ``(width, height)``.

    Pixels with a non-zero annotation id are opaque (255), the out-of-tissue
    background (annotation == 0) transparent (0). Resized NEAREST so the mask
    stays binary: bilinear interpolation would leave a halo around the brain
    silhouette.
    """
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
    """The atlas template section at *position_mm*, at the plane's angles,
    with the map from its pixels to the native plane's (:class:`Rendered`).

    *frame* crops to the brain silhouette plus a margin. The silhouette
    comes from the ANNOTATION, not from the render's non-zero
    pixels: reference volumes carry faint background noise that would put the
    bounding box back at the canvas edges. The image is the caller's own copy:
    the cached plane is never shared.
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
    plane = Rendered(image, pixel_to_native=np.eye(3))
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
    """The image of :func:`atlas_plane`: the atlas template section at
    *position_mm*, at the plane's angles, the caller's own copy."""
    return atlas_plane(ctx, state, position_mm, frame=frame, angles=angles).image


def atlas_sized(picture: Image.Image, long_edge: int) -> Image.Image:
    """*picture*, an atlas render at its own voxel size, at most *long_edge*.

    Shrunk to *long_edge* when larger; never upsampled, since the plane holds
    no detail finer than its voxels (a mouse section at 25 um is ~300-450 px).
    The same object when nothing changes.
    """
    if max(picture.size) <= int(long_edge):
        return picture
    return resize_long_edge(picture, int(long_edge))
