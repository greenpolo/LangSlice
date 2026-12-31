"""Raw channels drawn together, in colours."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from langslice.core.sections.reading import RGB_CHANNEL_NAMES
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
    step = max(1, int(math.ceil(math.sqrt(arrays[0].size / AUTO_SAMPLES))))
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


def composite(
    planes: Sequence[tuple[str, np.ndarray]],
    *,
    framed: Callable[[Image.Image], Image.Image],
    size: tuple[int, int],
) -> Image.Image:
    """Raw channels ``(name, float32 working plane)`` drawn together on an RGB picture of
    *size*: each stretched between its :func:`auto_limits`, sized by *framed*, added in its
    colour."""
    total = np.zeros((size[1], size[0], 3), dtype=np.float32)
    colours = channel_colors([name for name, _plane in planes])
    automatic = auto_limits([plane for _name, plane in planes])
    for (_name, plane), colour, (low, high) in zip(planes, colours, automatic, strict=True):
        top = high if high > low else low + 1.0
        stretched = np.clip((plane - low) / (top - low), 0.0, 1.0)
        drawn = framed(Image.fromarray((stretched * 255.0).astype(np.uint8)))
        shown = np.asarray(drawn, dtype=np.float32) / 255.0
        total += shown[..., None] * np.asarray(colour.rgb, dtype=np.float32)
    return Image.fromarray(np.clip(total, 0.0, 255.0).astype(np.uint8), mode="RGB")
