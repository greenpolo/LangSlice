"""The atlas plane at a position and cutting angles, as a picture: the template, the atlas's
other images, framed to the brain, with region lines."""

from __future__ import annotations

import logging
import threading
from dataclasses import replace

import numpy as np
from PIL import Image

from langslice.core.atlas.atlas import TEMPLATE, image_peak
from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes, SlicePlane
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import resize_long_edge
from langslice.core.pictures.borders import atlas_um_per_px, region_outlines
from langslice.core.pictures.captions import view_angles_label
from langslice.core.pictures.frame import Rendered, atlas_frame
from langslice.core.pictures.lines import (
    Placing,
    border_core,
    border_words,
    cased_coverage,
    lay_cased,
    zoom_box,
)
from langslice.core.pictures.requests import (
    BORDERS,
    AtlasRequest,
    atlas_channels,
    atlas_images_of,
    atlas_name,
    zoom_fractions,
)
from langslice.core.sections.channels import channel_colors
from langslice.core.sections.reading import mask_box
from langslice.core.stack.section import Angles
from langslice.core.stack.stack import Stack, plane_angles
from langslice.core.workspace import Workspace
from langslice.runtime.machine import memory_scaled

logger = logging.getLogger(__name__)

PLANE_CACHE_BASE = 128
ATLAS_IMAGE_PERCENTILE = 99.5
EMPTY_PLANE_PEAK_FRACTION = 1e-5
"""A template plane whose linear reslice peaks at or below this fraction of the template's
brightest voxel holds nothing and is drawn black: stretched to its own peak, a spline's rounding
noise or a millionth of a neighbouring plane would show at full brightness."""
_plane_lock = threading.Lock()


def template_picture(planes: AtlasPlanes) -> Image.Image:
    """The template on one plane, grayscale, stretched to its own brightest value; black where
    it holds nothing (:data:`EMPTY_PLANE_PEAK_FRACTION`)."""
    values = np.asarray(planes.sample(TEMPLATE, order=3), dtype=np.float32)
    touched = float(planes.sample(TEMPLATE, order=1).max(initial=0.0))
    empty = touched <= EMPTY_PLANE_PEAK_FRACTION * image_peak(planes.atlas, TEMPLATE)
    peak = 0.0 if empty else float(values.max(initial=0.0))
    if peak <= 0:
        return Image.fromarray(np.zeros(values.shape, dtype=np.uint8), mode="L")
    stretched = np.clip((values / peak) * 255.0, 0, 255)
    return Image.fromarray(stretched.astype(np.uint8), mode="L")


def brain_mask(planes: AtlasPlanes, target_size: tuple[int, int]) -> np.ndarray:
    """The atlas's silhouette on one plane at *target_size*: 255 where annotated."""
    mask = (planes.sample(ANNOTATION) != 0).astype(np.uint8) * 255
    shown = Image.fromarray(mask, mode="L").resize(target_size, resample=Image.Resampling.NEAREST)
    return np.asarray(shown, dtype=np.uint8)


def _planes(ws: Workspace, state: Stack, position_mm: float, angles: Angles) -> AtlasPlanes:
    return AtlasPlanes.at(ws.atlas, state.plane, position_mm, *angles)


def atlas_plane(
    ws: Workspace,
    state: Stack,
    position_mm: float,
    *,
    frame: bool = False,
    angles: Angles | None = None,
) -> Rendered:
    """The template at *position_mm* and *angles* (None: the stack's), with *frame* cropped to
    the brain's silhouette and a margin; kept, and the caller's own copy."""
    pitch, yaw = plane_angles(state, angles)
    key = (float(position_mm), str(state.plane), float(pitch), float(yaw), bool(frame))
    cache = ws.plane_cache
    with _plane_lock:
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
    if hit is not None:
        return replace(hit, image=hit.image.copy())
    planes = _planes(ws, state, position_mm, (pitch, yaw))
    image = template_picture(planes)
    plane = Rendered(
        image, atlas_frame(state.plane, SlicePlane(float(position_mm), pitch, yaw), image.size)
    )
    if frame:
        try:
            mask = brain_mask(planes, image.size)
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
    ws: Workspace,
    state: Stack,
    position_mm: float,
    *,
    frame: bool = False,
    angles: Angles | None = None,
) -> Image.Image:
    """The image of :func:`atlas_plane`."""
    return atlas_plane(ws, state, position_mm, frame=frame, angles=angles).image


def resized(picture: Image.Image, factor: float) -> Image.Image:
    """*picture* scaled by *factor* on both axes (the same object when that changes nothing)."""
    size = (max(1, round(picture.width * factor)), max(1, round(picture.height * factor)))
    if abs(factor - 1.0) < 1e-6 or size == picture.size:
        return picture
    resample = Image.Resampling.LANCZOS if factor < 1.0 else Image.Resampling.BILINEAR
    return picture.resize(size, resample)


def _image_plane(planes: AtlasPlanes, kind: str, labels: np.ndarray) -> np.ndarray:
    """Atlas image *kind* on the native grid of *labels*, stretched to 0..1."""
    values = np.asarray(planes.sample(kind, order=1), dtype=np.float32)
    if values.shape != labels.shape:
        shape = (labels.shape[1], labels.shape[0])
        values = np.asarray(
            Image.fromarray(values, mode="F").resize(shape, Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    inside = values[(labels > 0) & (values > 0)]
    top = float(np.percentile(inside, ATLAS_IMAGE_PERCENTILE)) if inside.size else 0.0
    if top <= 0:
        return np.zeros(values.shape, dtype=np.float32)
    return np.clip(values / top, 0.0, 1.0)


def atlas_image_picture(
    ws: Workspace, state: Stack, kinds: tuple[str, ...], position_mm: float, angles: Angles
) -> Image.Image | None:
    """The atlas images *kinds* on the native plane grid, coloured when several; None for the
    template alone."""
    images = tuple(kind for kind in kinds if kind != BORDERS)
    if images == (TEMPLATE,):
        return None
    planes = _planes(ws, state, position_mm, plane_angles(state, angles))
    labels = np.asarray(planes.sample(ANNOTATION))
    native = (labels.shape[1], labels.shape[0])
    if not images:
        return Image.new("L", native, 0)

    def gray(kind: str) -> np.ndarray:
        if kind != TEMPLATE:
            return _image_plane(planes, kind, labels)
        reference = template_picture(planes)
        if reference.size != native:
            reference = reference.resize(native, Image.Resampling.BILINEAR)
        return np.asarray(reference.convert("L"), dtype=np.float32) / 255.0

    if len(images) == 1:
        return Image.fromarray((gray(images[0]) * 255.0).astype(np.uint8), mode="L")
    total = np.zeros((*labels.shape, 3), dtype=np.float32)
    for kind, _word, rgb in channel_colors(images):
        total += gray(kind)[..., None] * np.asarray(rgb, dtype=np.float32)
    return Image.fromarray(np.clip(total, 0, 255).astype(np.uint8), mode="RGB")


def _brain_box(
    planes: AtlasPlanes, picture: Image.Image, labels: np.ndarray, position_mm: float
) -> tuple[int, int, int, int]:
    """The crop box of the brain on *picture*: its root mask, else its labels."""
    try:
        mask = brain_mask(planes, picture.size) > 0
    except IMAGE_FAILURES as exc:
        logger.warning(
            "atlas at %.3f mm: framed by its labels, no root mask (%s)", position_mm, exc
        )
        mask = labels > 0
    return mask_box(picture.size, mask) or (0, 0, picture.width, picture.height)


def _zoomed_box(
    box: tuple[int, int, int, int], fractions: tuple[float, ...]
) -> tuple[int, int, int, int]:
    """The part of *box* that *fractions* of it name."""
    inner = zoom_box(fractions, (box[2] - box[0], box[3] - box[1]))
    return (box[0] + inner[0], box[1] + inner[1], box[0] + inner[2], box[1] + inner[3])


def framed_atlas(
    ws: Workspace,
    state: Stack,
    look: AtlasRequest,
    angles: Angles,
    *,
    zoom_px: tuple[float, ...] = (),
    um_per_px: float | None = None,
) -> Rendered:
    """The atlas at *look*'s position and *angles*, framed to the brain, with its layers and
    lines: at most its long edge and never past the plane's voxels, or at exactly *um_per_px*.
    *zoom_px* is a window in pixels of the unzoomed picture."""

    def sized(picture: Image.Image) -> Image.Image:
        if um_per_px is not None:
            return resized(picture, atlas_um_per_px(ws.atlas) / float(um_per_px))
        if max(picture.size) <= look.edge:
            return picture
        return resize_long_edge(picture, look.edge)

    pitch, yaw = plane_angles(state, angles)
    channels = atlas_channels(ws, look.atlas_layers)
    lines = BORDERS in channels
    if atlas_images_of(ws, channels) == (TEMPLATE,) and not lines and not zoom_px:
        whole = atlas_plane(ws, state, look.position_mm, frame=True, angles=(pitch, yaw))
        return whole.cropped(sized(whole.image))
    planes = _planes(ws, state, look.position_mm, (pitch, yaw))
    labels = np.asarray(planes.sample(ANNOTATION))
    picture = atlas_image_picture(ws, state, channels, look.position_mm, (pitch, yaw))
    if picture is None:
        picture = template_picture(planes)
    native = (labels.shape[1], labels.shape[0])
    if picture.size != native:
        picture = picture.resize(native, Image.Resampling.BILINEAR)
    box = _brain_box(planes, picture, labels, look.position_mm)
    if zoom_px:
        box = _zoomed_box(box, zoom_fractions(zoom_px, sized(picture.crop(box)).size))
    cropped = picture.crop(box)
    frame = atlas_frame(state.plane, SlicePlane(float(look.position_mm), pitch, yaw), picture.size)
    shown = Rendered(picture, frame).cropped(sized(cropped).convert("RGB"), box)
    if not lines:
        return shown
    canvas = np.asarray(shown.image, dtype=np.uint8).copy()
    context = region_outlines(
        ws.atlas,
        look.position_mm,
        depth=look.depth,
        plane=state.plane,
        pitch_deg=pitch,
        yaw_deg=yaw,
    )
    at = Placing(origin=(box[0], box[1]), factor=shown.image.width / float(cropped.width))
    line, casing = cased_coverage(canvas.shape, context, look.border_thickness, at)
    core = border_core(look.border_color, canvas, line)
    lay_cased(canvas, core, line, casing)
    word = border_words(core) if context else ""
    return replace(shown, image=Image.fromarray(canvas, mode="RGB"), border_word=word)


def atlas_caption(
    ws: Workspace, state: Stack, look: AtlasRequest, angles: Angles, *, median: bool
) -> str:
    """The label burned into an atlas picture; *median*: the median of differing angles."""
    shown = view_angles_label(plane_angles(state, angles), median=median)
    name = atlas_name(ws, look.atlas_layers)
    return f"atlas {look.position_mm:.2f} mm{shown}" + ("" if name == TEMPLATE else f" {name}")
