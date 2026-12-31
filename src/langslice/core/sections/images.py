"""Section images: the named grayscale pictures of a section that ``look`` and every fit read.

A raw image is a plane of the image file. ``preprocessed``, the default of every picture and
fit, is the file as read in gray, computed from the working copy. An entry an older job folder
holds in ``SectionRecord.images`` is read from its PNG file.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from langslice.core.sections.reading import RGB_CHANNEL_NAMES, section_file
from langslice.core.stack.images import ImageRef, OpeningSource
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace
from langslice.runtime.machine import memory_scaled

PREPROCESSED = "preprocessed"
RAW: Literal["raw"] = "raw"
MADE: Literal["made"] = "made"
ImageKind = Literal["raw", "made"]
IMAGE_CACHE_BASE = 64
OPENING_SOURCE = OpeningSource(look="plain")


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


_CACHE_LOCK = threading.Lock()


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


def opening_plane(ws: Workspace, section_id: str) -> np.ndarray:
    """``preprocessed``: a colour file's luminance (PIL's ``L``), else its first raw channel."""
    names = raw_names(ws, section_id)
    if not colour_file(ws, section_id):
        return raw_plane(ws, section_id, names[0])

    def luminance() -> np.ndarray:
        planes = [Image.fromarray(raw_plane(ws, section_id, name)) for name in names]
        return np.asarray(Image.merge("RGB", planes).convert("L"), dtype=np.uint8)

    return _cached(ws, (section_id, "opening"), luminance)


def entry_of(section: SectionRecord, name: str) -> ImageRef | None:
    """The entry of image *name* an older job folder holds."""
    return section.images.get(name)


def plane_of(
    ws: Workspace, section_id: str, images: Mapping[str, ImageRef], name: str
) -> np.ndarray:
    """Section image *name* at the working copy's size (uint8 ``(H, W)``, unoriented): a raw
    plane, an older folder's file, or ``preprocessed``; ``ValueError`` for another name."""
    if name in raw_names(ws, section_id):
        return raw_plane(ws, section_id, name)
    entry = images.get(name)
    if entry is None and name == PREPROCESSED:
        return opening_plane(ws, section_id)
    if entry is None:
        known = ", ".join([*raw_names(ws, section_id), PREPROCESSED])
        raise ValueError(f"{section_id} has no section image {name!r}; its images: {known}")
    path = Path(entry.file)
    if not path.is_absolute():
        if ws.job_folder is None:
            raise ValueError("a made section image is read from the job folder; there is none")
        path = Path(ws.job_folder) / path

    def read() -> np.ndarray:
        with Image.open(path) as opened:
            return np.asarray(opened.convert("L"), dtype=np.uint8)

    return _cached(ws, (section_id, f"file:{entry.file}:{entry.digest}"), read)


def image_plane(ws: Workspace, section: SectionRecord, name: str) -> np.ndarray:
    """:func:`plane_of` for a section."""
    return plane_of(ws, section.id, section.images, name)
