"""A section alone and an atlas plane alone, framed for a picture."""

from __future__ import annotations

import logging
import math
from dataclasses import replace

import numpy as np
from PIL import Image

from langslice.core.atlas.borders import region_outlines
from langslice.core.atlas.images import TEMPLATE
from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes, SlicePlane
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.atlas_plane import (
    atlas_mask,
    atlas_plane,
    atlas_sized,
    resized,
    template_picture,
)
from langslice.core.pictures.frame import Rendered, atlas_frame, section_frame
from langslice.core.pictures.lines import (
    border_words,
    draw_polys,
    line_coverage,
    resolve_border_color,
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
from langslice.core.sections.images import SectionLook
from langslice.core.sections.reading import mask_box
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_scale, render_slice
from langslice.core.stack.section import Angles, SectionRecord
from langslice.core.stack.stack import Stack, plane_angles
from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)
ATLAS_IMAGE_PERCENTILE = 99.5


def _image_plane(planes: AtlasPlanes, kind: str, labels: np.ndarray) -> np.ndarray:
    """The atlas image *kind* on the native plane grid of *labels*, percentile-stretched to
    0..1."""
    values = np.asarray(planes.sample(kind, order=1), dtype=np.float32)
    if values.shape != labels.shape:
        values = np.asarray(
            Image.fromarray(values, mode="F").resize(
                (labels.shape[1], labels.shape[0]), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    inside = values[(labels > 0) & (values > 0)]
    top = float(np.percentile(inside, ATLAS_IMAGE_PERCENTILE)) if inside.size else 0.0
    if top <= 0:
        return np.zeros(values.shape, dtype=np.float32)
    return np.clip(values / top, 0.0, 1.0)


def atlas_image_picture(
    ctx: Workspace,
    state: Stack,
    kinds: tuple[str, ...],
    position_mm: float,
    *,
    angles: Angles | None = None,
) -> Image.Image | None:
    """The atlas images *kinds* on the native plane grid at *angles*; None is the template alone."""
    images = tuple(kind for kind in kinds if kind != BORDERS)
    if images == (TEMPLATE,):
        return None
    planes = AtlasPlanes.at(ctx.atlas, state.plane, position_mm, *plane_angles(state, angles))
    labels = np.asarray(planes.sample(ANNOTATION))
    shape = labels.shape
    if not images:
        return Image.new("L", (shape[1], shape[0]), 0)

    def gray(kind: str) -> np.ndarray:
        if kind != TEMPLATE:
            return _image_plane(planes, kind, labels)
        reference = template_picture(planes)
        if reference.size != (shape[1], shape[0]):
            reference = reference.resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
        return np.asarray(reference.convert("L"), dtype=np.float32) / 255.0

    if len(images) == 1:
        return Image.fromarray((gray(images[0]) * 255.0).astype(np.uint8), mode="L")
    total = np.zeros((*shape, 3), dtype=np.float32)
    for kind, _word, rgb in channel_colors(images):
        total += gray(kind)[..., None] * np.asarray(rgb, dtype=np.float32)
    return Image.fromarray(np.clip(total, 0, 255).astype(np.uint8), mode="RGB")


def framed_um_per_px(
    ws: Workspace, record: SectionRecord, working_um: float, *, long_edge: int
) -> float:
    """Micrometres per pixel of the render at *long_edge*; *working_um* the working copy's."""
    working = render_scale(ws, record.id, PREVIEW_LONG_EDGE)
    return float(working_um) * render_scale(ws, record.id, long_edge) / working


def _crop_fraction(whole: Rendered, zoom: tuple[float, ...]) -> Rendered:
    box = zoom_box(list(zoom), whole.image.size)
    return whole.cropped(whole.image.crop(box), box)


def framed_section(
    ctx: Workspace,
    record: SectionRecord,
    look: SectionLook,
    long_edge: int,
    zoom_px: tuple[float, ...] = (),
) -> Rendered:
    """One section as corrected, the whole image, in *look* at *long_edge*, with its frame.

    *zoom_px* (pixels of the unzoomed picture) renders the section larger (never past its working
    copy) and crops that window.
    """
    whole = render_slice(ctx, record, long_edge=long_edge, look=look)
    if not zoom_px:
        return Rendered(
            whole, section_frame(record.id, record.rotation_deg, record.flip, whole.size)
        )
    window = zoom_fractions(zoom_px, whole.size)
    x0, y0, x1, y1 = window
    extent = max(abs(x1 - x0), abs(y1 - y0), 1e-3)
    larger = render_slice(
        ctx,
        record,
        long_edge=int(math.ceil(long_edge / min(1.0, extent))),
        look=look,
    )
    return _crop_fraction(
        Rendered(larger, section_frame(record.id, record.rotation_deg, record.flip, larger.size)),
        tuple(window),
    )


def framed_atlas(
    ctx: Workspace,
    state: Stack,
    position_mm: float,
    look: AtlasRequest,
    *,
    long_edge: int,
    zoom_px: tuple[float, ...] = (),
    um_per_px: float | None = None,
    angles: Angles | None = None,
) -> Rendered:
    """The atlas at *position_mm*, framed to its anatomy, with *look*'s atlas layers and lines, and
    its frame.

    At *angles*: a section's own for a picture beside that section, the stack's view angles for one
    without. At most *long_edge* and never upsampled past the plane's own voxels, unless
    *um_per_px*: then drawn at exactly that scale. *zoom_px* is a window in pixels of the unzoomed
    picture.
    """
    from langslice.core.atlas.borders import atlas_um_per_px

    edge = int(long_edge)

    def sized(picture: Image.Image) -> Image.Image:
        if um_per_px is not None:
            return resized(picture, atlas_um_per_px(ctx.atlas) / float(um_per_px))
        return atlas_sized(picture, edge)

    pitch, yaw = plane_angles(state, angles)
    channels = atlas_channels(ctx, look.atlas_layers)
    lines = BORDERS in channels
    if atlas_images_of(ctx, channels) == ("template",) and not lines and not zoom_px:
        whole = atlas_plane(ctx, state, position_mm, frame=True, angles=(pitch, yaw))
        return whole.cropped(sized(whole.image))
    plane = state.plane
    planes = AtlasPlanes.at(ctx.atlas, plane, position_mm, pitch, yaw)
    labels = np.asarray(planes.sample(ANNOTATION))
    picture = atlas_image_picture(ctx, state, channels, position_mm, angles=(pitch, yaw))
    if picture is None:
        picture = template_picture(planes)
    native = (labels.shape[1], labels.shape[0])
    if picture.size != native:
        picture = picture.resize(native, Image.Resampling.BILINEAR)
    try:
        mask = atlas_mask(ctx, state, position_mm, picture.size, angles=(pitch, yaw)) > 0
    except IMAGE_FAILURES as exc:
        logger.warning(
            "atlas at %.3f mm: framed by its labels, no root mask (%s)", position_mm, exc
        )
        mask = labels > 0
    box = mask_box(picture.size, mask) or (0, 0, picture.width, picture.height)
    if zoom_px:
        whole = sized(picture.crop(box)).size
        inner = zoom_box(list(zoom_fractions(zoom_px, whole)), (box[2] - box[0], box[3] - box[1]))
        box = (box[0] + inner[0], box[1] + inner[1], box[0] + inner[2], box[1] + inner[3])
    cropped = picture.crop(box)
    whole_plane = Rendered(
        picture, atlas_frame(plane, SlicePlane(float(position_mm), pitch, yaw), picture.size)
    )
    shown = whole_plane.cropped(sized(cropped).convert("RGB"), box)
    if not lines:
        return shown
    factor = shown.image.width / float(cropped.width)
    canvas = np.asarray(shown.image, dtype=np.uint8).copy()
    context = region_outlines(
        ctx.atlas, position_mm, depth=look.depth, plane=plane, pitch_deg=pitch, yaw_deg=yaw
    )
    origin = (box[0], box[1])
    coverage = (
        line_coverage(
            canvas.shape[:2],
            context,
            thickness=look.border_thickness,
            origin=origin,
            factor=factor,
        )
        if context
        else None
    )
    core, _ = resolve_border_color(
        look.border_color,
        look.border_thickness,
        rgb=canvas,
        coverage=coverage,
    )
    if context:
        draw_polys(
            canvas,
            context,
            core,
            thickness=look.border_thickness,
            origin=origin,
            factor=factor,
        )
    return replace(
        shown,
        image=Image.fromarray(canvas, mode="RGB"),
        border_word=border_words(core) if context else "",
    )


def atlas_caption(
    ws: Workspace,
    state: Stack,
    position_mm: float,
    look: AtlasRequest,
    *,
    angles: Angles | None = None,
    median: bool = False,
) -> str:
    """The label burned into an atlas picture at *angles*; *median*: median of differing angles."""
    from langslice.core.pictures.captions import view_angles_label

    shown = view_angles_label(plane_angles(state, angles), median=median)
    name = atlas_name(ws, look.atlas_layers)
    extra = "" if name == TEMPLATE else f" {name}"
    return f"atlas {position_mm:.2f} mm{shown}{extra}"


__all__ = [
    "atlas_caption",
    "atlas_image_picture",
    "framed_atlas",
    "framed_section",
]
