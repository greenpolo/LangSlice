"""Raw channels drawn together, in colours."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from langslice.core.sections.reading import (
    RGB_CHANNEL_NAMES,
    IntensityRange,
    working_intensity_ranges,
)
from langslice.core.workspace import Workspace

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
    """Whether *names* are the red, green and blue of a colour file's one page.

    Drawn together they are the file's own colours (``{"file": True}``), never each channel
    stretched on its own: a stretch per channel turns a pale brightfield stain dark and shifts
    its hue. Pages the host named red, green and blue are channels, stretched as any are.
    """
    if sorted(names) != sorted(RGB_CHANNEL_NAMES):
        return False
    listed = ctx.settings.channel_names
    if listed is not None and tuple(listed) == RGB_CHANNEL_NAMES:
        return False
    return tuple(ctx.section_channels(section_id)[0]) == RGB_CHANNEL_NAMES


def intensity_ranges(ctx: Workspace, section_id: str) -> dict[str, IntensityRange]:
    """Each raw channel's map from file intensities to its working plane (cached)."""
    cached = ctx.intensity_cache.get(section_id)
    if cached is None:
        names = ctx.channel_names(section_id)
        pages = working_intensity_ranges(ctx.image_path(section_id))
        ranges = pages * len(names) if len(pages) == 1 else pages
        cached = dict(zip(names, ranges, strict=False))
        ctx.intensity_cache[section_id] = cached
    return cached


def auto_limits(planes: Sequence[np.ndarray]) -> list[tuple[float, float]]:
    """Each plane's automatic contrast limits, as plane values."""
    arrays = [np.asarray(plane, dtype=np.float32) for plane in planes]
    if not arrays:
        return []
    step = max(1, int(math.ceil(math.sqrt(arrays[0].size / AUTO_SAMPLES))))
    sampled = [array[::step, ::step] for array in arrays]

    def spread(values: np.ndarray) -> tuple[float, float]:
        low, high = (float(v) for v in np.percentile(values, OVERLAY_STRETCH))
        return (low, high if high > low else low + 1.0)

    fallback = [spread(values) for values in sampled]
    mean = np.mean(np.stack(sampled), axis=0)
    border = np.concatenate([mean[0], mean[-1], mean[:, 0], mean[:, -1]])
    if float(np.median(border)) > float(np.median(mean)):
        return fallback
    scanned = mean > 0
    if scanned.sum() < 100:
        return fallback
    values = np.clip(mean[scanned], 0, 255).astype(np.uint8).reshape(-1, 1)
    threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue = mean > threshold
    background = ~tissue
    if tissue.sum() < 100 or background.sum() < 100:
        return fallback
    out: list[tuple[float, float]] = []
    for values, default in zip(sampled, fallback, strict=True):
        low = float(np.median(values[background]))
        high = float(np.percentile(values[tissue], TISSUE_WHITE_PERCENTILE))
        out.append((low, high) if high > low else default)
    return out


def composite(
    planes: Sequence[tuple[str, np.ndarray]],
    *,
    framed: Callable[[Image.Image], Image.Image],
    size: tuple[int, int],
) -> Image.Image:
    """Raw channels drawn together: an RGB picture of *size*.

    *planes* are ``(name, plane)`` at working size (float32, 0..255); *framed*
    sizes a working-size picture as the render does. Each channel is stretched
    between its automatic limits (measured on all of *planes*), then added in
    its colour.
    """
    names = [name for name, _plane in planes]
    colours = channel_colors(names)
    total = np.zeros((size[1], size[0], 3), dtype=np.float32)
    automatic = auto_limits([plane for _name, plane in planes])
    for (_name, plane), (_n, _word, rgb), (low, high) in zip(
        planes, colours, automatic, strict=True
    ):
        if high <= low:
            high = low + 1.0
        stretched = np.clip((plane - low) / (high - low), 0.0, 1.0)
        shown = (
            np.asarray(
                framed(Image.fromarray((stretched * 255.0).astype(np.uint8))), dtype=np.float32
            )
            / 255.0
        )
        total += shown[..., None] * np.asarray(rgb, dtype=np.float32)
    return Image.fromarray(np.clip(total, 0.0, 255.0).astype(np.uint8), mode="RGB")
