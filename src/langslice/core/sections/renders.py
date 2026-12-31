"""Sections as the run sees them: the renders every picture and fit start from."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from langslice.core.sections import channels, images
from langslice.core.sections.images import (
    PREPROCESSED_LOOK,
    Channels,
    FileColours,
    OneImage,
    SectionLook,
)
from langslice.core.sections.reading import prepared_size
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace
from langslice.runtime.files import atomic_file

PREVIEW_LONG_EDGE = 512
"""The render every picture and fit starts from, the only one kept as a file (a larger one is
rebuilt from the working copy in about 0.1 s rather than kept)."""

_ROTATE_OPS = {
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}


def render_slice(
    ctx: Workspace,
    record: SectionRecord,
    *,
    long_edge: int = PREVIEW_LONG_EDGE,
    look: SectionLook = PREPROCESSED_LOOK,
) -> Image.Image:
    """One section in *look*, turned and flipped, at most *long_edge* on its long side; every
    look at the same size. Cached on *ctx* and shared: never change it in place."""
    entry = images.entry_of(record, look.name) if isinstance(look, OneImage) else None
    token = repr(look) if entry is None else f"{look!r}:{entry.digest}"
    key = (record.id, record.flip, record.rotation_deg, long_edge, token)
    cached = ctx.render_cache.get(key)
    if cached is not None:
        return cached
    stored = None
    if long_edge <= PREVIEW_LONG_EDGE:
        stored = ctx.kept_file(record.id, ["render", *key[1:]], ".png")
    kept = None if stored is None else _kept_render(stored)
    if kept is not None:
        ctx.render_cache[key] = kept
        return kept
    working, _factor = ctx.working_size(record.id)
    prepped = _look_image(ctx, record, look, prepared_size(working, max_long_edge=long_edge))
    rotate = _ROTATE_OPS.get(int(record.rotation_deg) % 360)
    if rotate is not None:
        prepped = prepped.transpose(rotate)
    if record.flip:
        prepped = prepped.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    ctx.render_cache[key] = prepped
    if stored is not None:
        held = io.BytesIO()
        prepped.save(held, format="PNG", compress_level=1)
        with contextlib.suppress(OSError), atomic_file(stored) as handle:
            handle.write(held.getvalue())
    return prepped


def _kept_render(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as held:
            held.load()
            return held.copy()
    except (OSError, ValueError):
        return None


def render_scale(ctx: Workspace, section_id: str, long_edge: int) -> float:
    """File pixels per pixel of the section's render at *long_edge*, in every look."""
    working, file_px_per_px = ctx.working_size(section_id)
    size = prepared_size(working, max_long_edge=long_edge)
    return file_px_per_px * working[0] / float(size[0])


def _look_image(
    ctx: Workspace, record: SectionRecord, look: SectionLook, size: tuple[int, int]
) -> Image.Image:
    def framed(image: Image.Image) -> Image.Image:
        return image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)

    def gray(plane: np.ndarray) -> Image.Image:
        held = np.asarray(plane, dtype=np.uint8)
        return framed(Image.fromarray(np.stack([held, held, held], axis=-1)))

    match look:
        case FileColours():
            names = images.raw_names(ctx, record.id)
            if not images.colour_file(ctx, record.id):
                return gray(images.raw_plane(ctx, record.id, names[0]))
            planes = [Image.fromarray(images.raw_plane(ctx, record.id, name)) for name in names]
            return framed(Image.merge("RGB", planes))
        case Channels(names=names):
            shown = [
                (name, np.asarray(images.raw_plane(ctx, record.id, name), dtype=np.float32))
                for name in names
            ]
            return channels.composite(shown, framed=framed, size=size)
        case OneImage(name=name):
            return gray(images.image_plane(ctx, record, name))


def canvas_um_per_px(
    ctx: Workspace, record: SectionRecord, *, long_edge: int = PREVIEW_LONG_EDGE
) -> tuple[float | None, str]:
    """``(micrometres per RENDER pixel, source)``; ``(None, "")`` when nothing gives one."""
    from_file, source = ctx.calibration(record.id)
    if from_file is None:
        return None, source
    return from_file * render_scale(ctx, record.id, long_edge), source


def shown_section(
    ctx: Workspace,
    record: SectionRecord,
    section: Image.Image,
    um_per_px: float,
    look: SectionLook = PREPROCESSED_LOOK,
    *,
    long_edge: int = PREVIEW_LONG_EDGE,
) -> tuple[Image.Image, float, tuple[float, float]]:
    """``(render, um per pixel, (fx, fy) from the fit frame onto it)`` a picture of *section*
    (the :data:`PREVIEW_LONG_EDGE` frame every fit works on) is drawn from, in *look*."""
    if long_edge == PREVIEW_LONG_EDGE and look == PREPROCESSED_LOOK:
        return section, um_per_px, (1.0, 1.0)
    shown = render_slice(ctx, record, long_edge=int(long_edge), look=look)
    fx = shown.width / float(section.width)
    fy = shown.height / float(section.height)
    return shown, um_per_px / fx, (fx, fy)


def rescale_section_matrix(matrix: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """A 2x3 on a section frame, re-expressed on the same frame scaled by (fx, fy)."""
    square = np.vstack([np.asarray(matrix, dtype=np.float64).reshape(2, 3), [0.0, 0.0, 1.0]])
    scale = np.diag([fx, fy, 1.0])
    return (scale @ square @ np.diag([1.0 / fx, 1.0 / fy, 1.0]))[:2]
