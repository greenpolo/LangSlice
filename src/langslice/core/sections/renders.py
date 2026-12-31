"""Sections as the run sees them: the renders every picture and fit start from."""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

_ROTATE_OPS = {
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}


def look_token(record: SectionRecord, look: SectionLook) -> str:
    """The render-cache slot of a look on *record*: the look, and the digest of an older
    folder's made image it names."""
    entry = images.entry_of(record, look.name) if isinstance(look, OneImage) else None
    return repr(look) if entry is None else f"{look!r}:{entry.digest}"


def render_cache_key(
    record: SectionRecord, *, long_edge: int, look: SectionLook = PREPROCESSED_LOOK
) -> tuple[str, bool, int, int, str]:
    """The key a render is cached under: the section plus everything it shows."""
    return (record.id, record.flip, record.rotation_deg, long_edge, look_token(record, look))


def render_slice(
    ctx: Workspace,
    record: SectionRecord,
    *,
    long_edge: int = PREVIEW_LONG_EDGE,
    look: SectionLook = PREPROCESSED_LOOK,
) -> Image.Image:
    """One section as the run sees it in *look*, sized and oriented.

    Every look is drawn at the same size, so geometry never depends on the image drawn, and
    the whole image frame is always drawn.

    *long_edge* is a ceiling, never a target: a smaller source is returned at
    its own size. Renders are cached on *ctx*, so the returned image is shared:
    never mutate it in place.
    """
    key = render_cache_key(record, long_edge=long_edge, look=look)
    cached = ctx.render_cache.get(key)
    if cached is not None:
        return cached
    stored = _render_file(ctx, key, long_edge)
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
        _keep(stored, prepped)
    return prepped


def render_scale(ctx: Workspace, section_id: str, long_edge: int) -> float:
    """File pixels per pixel of the section's render at *long_edge*, in every look."""
    working, file_px_per_px = ctx.working_size(section_id)
    size = prepared_size(working, max_long_edge=long_edge)
    return file_px_per_px * working[0] / float(size[0])


@dataclass(frozen=True)
class _RenderFiles:
    """Renders up to *largest_edge* pixels are kept as files.

    Only the :data:`PREVIEW_LONG_EDGE` render every picture and fit starts from is kept. A
    larger one is rebuilt from the working copy in about 0.1 s (about 1 s from a 6336 px file
    for a raw look) rather than kept, since a 2 MB file for each size asked fills gigabytes
    over a long run.
    """

    largest_edge: int = PREVIEW_LONG_EDGE


RENDER_FILES = _RenderFiles()


def _render_file(
    ctx: Workspace, key: tuple[str, bool, int, int, str], long_edge: int
) -> Path | None:
    """The file render *key* is kept in; None for no job folder or a large render."""
    if long_edge > RENDER_FILES.largest_edge:
        return None
    return ctx.kept_file(key[0], ["render", *key[1:]], ".png")


def _kept_render(path: Path) -> Image.Image | None:
    """The render kept in *path*; None when missing or unreadable."""
    try:
        with Image.open(path) as held:
            held.load()
            return held.copy()
    except (OSError, ValueError):
        return None


def _keep(path: Path, image: Image.Image) -> None:
    held = io.BytesIO()
    try:
        image.save(held, format="PNG", compress_level=1)
    except (OSError, ValueError):
        return
    with contextlib.suppress(OSError), atomic_file(path) as handle:
        handle.write(held.getvalue())


def _gray(plane: Any) -> Image.Image:
    held = np.asarray(plane, dtype=np.uint8)
    return Image.fromarray(np.stack([held, held, held], axis=-1))


def _look_image(
    ctx: Workspace,
    record: SectionRecord,
    look: SectionLook,
    size: tuple[int, int],
) -> Image.Image:

    def framed(image: Image.Image) -> Image.Image:
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return image

    match look:
        case FileColours():
            names = images.raw_names(ctx, record.id)
            if not images.colour_file(ctx, record.id):
                return framed(_gray(images.raw_plane(ctx, record.id, names[0])))
            planes = [Image.fromarray(images.raw_plane(ctx, record.id, name)) for name in names]
            return framed(Image.merge("RGB", planes))
        case Channels(names=names):
            shown = [
                (name, np.asarray(images.raw_plane(ctx, record.id, name), dtype=np.float32))
                for name in names
            ]
            return channels.composite(shown, framed=framed, size=size)
        case OneImage(name=name):
            return framed(_gray(images.image_plane(ctx, record, name)))


def canvas_um_per_px(
    ctx: Workspace,
    record: SectionRecord,
    *,
    long_edge: int = PREVIEW_LONG_EDGE,
) -> tuple[float | None, str]:
    """``(micrometres per pixel of the RENDER, source)`` for one section.

    The file's pixel size times the render's downsample factor; ``(None, "")``
    when neither the file nor the host supplies one.
    """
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
    """The render a PICTURE of *section* is drawn from, *long_edge* at most.

    *section* is the :data:`PREVIEW_LONG_EDGE` working frame every fit and
    transform is computed on, *um_per_px* its calibration. At that size with
    the default *look* they come back with factors ``(1.0, 1.0)``; otherwise a
    render of the section in *look* at *long_edge* (never upsampled past the
    working copy), its micrometres per pixel, and the ``(fx, fy)`` carrying
    working-frame pixels onto it.
    """
    if long_edge == PREVIEW_LONG_EDGE and look == PREPROCESSED_LOOK:
        return section, um_per_px, (1.0, 1.0)
    shown = render_slice(ctx, record, long_edge=int(long_edge), look=look)
    fx = shown.width / float(section.width)
    fy = shown.height / float(section.height)
    return shown, um_per_px / fx, (fx, fy)


def rescale_section_matrix(matrix: Any, fx: float, fy: float) -> np.ndarray:
    """A 2x3 on a section frame, re-expressed on the same frame scaled by (fx, fy)."""
    square = np.vstack([np.asarray(matrix, dtype=np.float64).reshape(2, 3), [0.0, 0.0, 1.0]])
    scale = np.diag([fx, fy, 1.0])
    return (scale @ square @ np.diag([1.0 / fx, 1.0 / fy, 1.0]))[:2]
