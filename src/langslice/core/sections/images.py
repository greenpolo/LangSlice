"""Section images: the named grayscale pictures of a section that ``look`` and every fit read,
their renders and the colours of raw channels drawn together.

A raw image is a plane of the image file. ``preprocessed``, the default of every picture and
fit, is the file as read in gray, computed from the working copy. An entry an older job folder
holds in ``SectionRecord.images`` is read from its PNG file.
"""

from __future__ import annotations

import contextlib
import io
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import cv2
import numpy as np
from PIL import Image

from langslice.core.sections.reading import RGB_CHANNEL_NAMES, prepared_size, section_file
from langslice.core.stack.images import OpeningSource
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace
from langslice.runtime.files import atomic_file
from langslice.runtime.machine import memory_scaled

PREPROCESSED = "preprocessed"
RAW: Literal["raw"] = "raw"
MADE: Literal["made"] = "made"
ImageKind = Literal["raw", "made"]
IMAGE_CACHE_BASE = 64
OPENING_SOURCE = OpeningSource(look="plain")
PREVIEW_LONG_EDGE = 512
"""The render every picture and fit starts from, the only one kept as a file (a larger one is
rebuilt from the working copy in about 0.1 s rather than kept)."""
OVERLAY_PALETTE: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("green", (0, 255, 0)),
    ("magenta", (255, 0, 255)),
    ("cyan", (0, 255, 255)),
    ("yellow", (255, 255, 0)),
    ("red", (255, 0, 0)),
    ("blue", (0, 96, 255)),
)
NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
}
OVERLAY_STRETCH = (1.0, 99.5)
TISSUE_WHITE_PERCENTILE = 95.0
AUTO_SAMPLES = 1_000_000
_ROTATE_OPS = {
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class OneImage:
    """One section image alone, in gray: a raw channel, ``preprocessed`` or an older folder's
    made image."""

    name: str = PREPROCESSED


@dataclass(frozen=True)
class Channels:
    """Raw channels drawn together, each in its own colour."""

    names: tuple[str, ...]


@dataclass(frozen=True)
class FileColours:
    """The file in its own colours: a colour file's red, green and blue, unstretched."""


SectionLook = OneImage | Channels | FileColours
PREPROCESSED_LOOK = OneImage()


def opening_words(source: OpeningSource) -> str:
    """What an opening image is, in the job statement's words (older folders hold
    ``adaptive`` ones)."""
    if source.look == "adaptive":
        return "automatic channel weights by tissue coverage, CLAHE clip 4 on 8x8 tiles"
    return "the file as read, in gray, unenhanced"


def raw_names(ws: Workspace, section_id: str) -> list[str]:
    """The section's raw channels, in file order."""
    return list(ws.channel_names(section_id))


def image_names(ws: Workspace, section: SectionRecord) -> list[str]:
    """Every image a fit or a picture reads by name: raw channels, then ``preprocessed``."""
    raw = raw_names(ws, section.id)
    return [*raw, *([] if PREPROCESSED in raw else [PREPROCESSED])]


def kind_of(ws: Workspace, section: SectionRecord, name: str) -> ImageKind | None:
    """``raw``, ``made`` (``preprocessed``) or None (no such image on the section)."""
    if name in raw_names(ws, section.id):
        return RAW
    return MADE if name == PREPROCESSED else None


def _cached(ws: Workspace, key: tuple[str, str], make: Callable[[], np.ndarray]) -> np.ndarray:
    """*key*'s plane from the workspace cache, least recently used out past a memory-scaled size."""
    cache = ws.image_cache
    with _CACHE_LOCK:
        held = cache.get(key)
        if held is not None:
            cache.move_to_end(key)
            return held
    made = make()
    with _CACHE_LOCK:
        cache[key] = made
        while len(cache) > memory_scaled(IMAGE_CACHE_BASE):
            cache.popitem(last=False)
    return made


def raw_plane(ws: Workspace, section_id: str, name: str) -> np.ndarray:
    """Raw channel *name* at the working copy's size (uint8, unoriented)."""
    names, planes = ws.section_channels(section_id)
    if name not in names:
        raise ValueError(
            f"{section_id} has no raw channel {name!r}; its channels: {', '.join(names)}"
        )
    size = ws.working_size(section_id)[0]

    def plane() -> np.ndarray:
        image = Image.fromarray(np.asarray(planes[names.index(name)], dtype=np.uint8))
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8)

    return _cached(ws, (section_id, f"raw:{name}"), plane)


def colour_file(ws: Workspace, section_id: str) -> bool:
    """Whether the section's file is one colour page (raw channels red, green and blue)."""
    names = ws.channel_names(section_id)
    return names == RGB_CHANNEL_NAMES and section_file(ws.image_path(section_id)).pages == 1


def image_plane(ws: Workspace, section: SectionRecord, name: str) -> np.ndarray:
    """Section image *name* at the working copy's size (uint8 ``(H, W)``, unoriented): a raw
    plane, ``preprocessed`` (a colour file's luminance, PIL's ``L``, else its first raw channel)
    or an older folder's file; ``ValueError`` for another name."""
    names = raw_names(ws, section.id)
    if name in names:
        return raw_plane(ws, section.id, name)
    entry = section.images.get(name)
    if entry is None and name == PREPROCESSED and not colour_file(ws, section.id):
        return raw_plane(ws, section.id, names[0])
    if entry is None and name == PREPROCESSED:

        def luminance() -> np.ndarray:
            planes = [Image.fromarray(raw_plane(ws, section.id, held)) for held in names]
            return np.asarray(Image.merge("RGB", planes).convert("L"), dtype=np.uint8)

        return _cached(ws, (section.id, "opening"), luminance)
    if entry is None:
        known = ", ".join([*names, PREPROCESSED])
        raise ValueError(f"{section.id} has no section image {name!r}; its images: {known}")
    path = Path(entry.file)
    if not path.is_absolute():
        if ws.job_folder is None:
            raise ValueError("a made section image is read from the job folder; there is none")
        path = Path(ws.job_folder) / path

    def read() -> np.ndarray:
        with Image.open(path) as opened:
            return np.asarray(opened.convert("L"), dtype=np.uint8)

    return _cached(ws, (section.id, f"file:{entry.file}:{entry.digest}"), read)


class ChannelColour(NamedTuple):
    """One channel of an overlay: its name, its colour in words and as RGB."""

    name: str
    word: str
    rgb: tuple[int, int, int]


def channel_colors(names: Sequence[str]) -> list[ChannelColour]:
    """The colour of each channel of an overlay, in order."""
    taken = {name.lower() for name in names if name.lower() in NAMED_COLORS}
    palette = [entry for entry in OVERLAY_PALETTE if entry[0] not in taken]
    out: list[ChannelColour] = []
    for name in names:
        key = name.lower()
        if key in NAMED_COLORS:
            out.append(ChannelColour(name, key, NAMED_COLORS[key]))
        else:
            word, rgb = palette.pop(0) if palette else ("white", (255, 255, 255))
            out.append(ChannelColour(name, word, rgb))
    return out


def colour_words(names: Sequence[str]) -> str:
    """The channels of an overlay in words: ``red + green + blue`` or ``DAPI cyan + GFP green``."""
    return " + ".join(
        name if name.lower() == word else f"{name} {word}"
        for name, word, _rgb in channel_colors(names)
    )


def colour_page(ctx: Workspace, section_id: str, names: Sequence[str]) -> bool:
    """Whether *names* are the red, green and blue of a colour file's one page, drawn in the
    file's own colours (a stretch per channel would darken a pale stain and shift its hue);
    pages the host named red, green and blue are channels like any."""
    if sorted(names) != sorted(RGB_CHANNEL_NAMES):
        return False
    listed = ctx.settings.channel_names
    if listed is not None and tuple(listed) == RGB_CHANNEL_NAMES:
        return False
    return tuple(ctx.section_channels(section_id)[0]) == RGB_CHANNEL_NAMES


def auto_limits(planes: Sequence[np.ndarray]) -> list[tuple[float, float]]:
    """Each plane's automatic contrast limits, as plane values: background median to tissue
    95th percentile, else the 1 to 99.5 percentiles."""
    arrays = [np.asarray(plane, dtype=np.float32) for plane in planes]
    if not arrays:
        return []
    step = max(1, math.ceil(math.sqrt(arrays[0].size / AUTO_SAMPLES)))
    sampled = [array[::step, ::step] for array in arrays]

    def spread(values: np.ndarray) -> tuple[float, float]:
        low, high = (float(v) for v in np.percentile(values, OVERLAY_STRETCH))
        return (low, high if high > low else low + 1.0)

    fallback = [spread(values) for values in sampled]
    mean = np.asarray(np.mean(np.stack(sampled), axis=0), np.float32)
    border = np.concatenate([mean[0], mean[-1], mean[:, 0], mean[:, -1]])
    scanned = mean > 0
    if float(np.median(border)) > float(np.median(mean)) or scanned.sum() < 100:
        return fallback
    values = np.clip(mean[scanned], 0, 255).astype(np.uint8).reshape(-1, 1)
    threshold = float(cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    tissue = mean > threshold
    if tissue.sum() < 100 or (~tissue).sum() < 100:
        return fallback
    out: list[tuple[float, float]] = []
    for values, default in zip(sampled, fallback, strict=True):
        low = float(np.median(values[~tissue]))
        high = float(np.percentile(values[tissue], TISSUE_WHITE_PERCENTILE))
        out.append((low, high) if high > low else default)
    return out


def render_slice(
    ctx: Workspace,
    record: SectionRecord,
    *,
    long_edge: int = PREVIEW_LONG_EDGE,
    look: SectionLook = PREPROCESSED_LOOK,
) -> Image.Image:
    """One section in *look*, turned and flipped, at most *long_edge* on its long side; every
    look at the same size. Cached on *ctx* and shared: never change it in place."""
    entry = record.images.get(look.name) if isinstance(look, OneImage) else None
    token = repr(look) if entry is None else f"{look!r}:{entry.digest}"
    key = (record.id, record.flip, record.rotation_deg, long_edge, token)
    cached = ctx.render_cache.get(key)
    if cached is not None:
        return cached
    stored = None
    if long_edge <= PREVIEW_LONG_EDGE:
        stored = ctx.kept_file(record.id, ["render", *key[1:]], ".png")
    if stored is not None:
        with contextlib.suppress(OSError, ValueError), Image.open(stored) as held:
            held.load()
            ctx.render_cache[key] = held.copy()
            return ctx.render_cache[key]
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
            names = raw_names(ctx, record.id)
            if not colour_file(ctx, record.id):
                return gray(raw_plane(ctx, record.id, names[0]))
            planes = [Image.fromarray(raw_plane(ctx, record.id, name)) for name in names]
            return framed(Image.merge("RGB", planes))
        case Channels(names=names):
            shown = [np.asarray(raw_plane(ctx, record.id, name), np.float32) for name in names]
            total = np.zeros((size[1], size[0], 3), dtype=np.float32)
            colours = channel_colors(names)
            limits = auto_limits(shown)
            for plane, colour, (low, high) in zip(shown, colours, limits, strict=True):
                top = high if high > low else low + 1.0
                stretched = np.clip((plane - low) / (top - low), 0.0, 1.0)
                drawn = framed(Image.fromarray((stretched * 255.0).astype(np.uint8)))
                total += (np.asarray(drawn, np.float32) / 255.0)[..., None] * np.asarray(
                    colour.rgb, dtype=np.float32
                )
            return Image.fromarray(np.clip(total, 0.0, 255.0).astype(np.uint8), mode="RGB")
        case OneImage(name=name):
            return gray(image_plane(ctx, record, name))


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
