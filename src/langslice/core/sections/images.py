"""Section images: the named grayscale pictures of a section that ``look`` and every fit read.

A raw image is a plane of the image file, never edited. ``preprocessed`` is the file as read in
gray, computed from the working copy, and is the default of every picture and fit. An entry an
older job folder holds in ``SectionRecord.images`` is read from its PNG file.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from langslice.core.sections.reading import RGB_CHANNEL_NAMES, page_count
from langslice.core.stack.images import ImageRef
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace
from langslice.runtime.machine import memory_scaled

PREPROCESSED = "preprocessed"
RAW: Literal["raw"] = "raw"
MADE: Literal["made"] = "made"
ImageKind = Literal["raw", "made"]
IMAGE_CACHE_BASE = 64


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

OPENING_SOURCE: dict[str, Any] = {"opening": "plain"}
"""The ``source`` of the computed ``preprocessed`` image."""


def opening_words(source: Mapping[str, Any]) -> str:
    """What an opening image is, in the job statement's words; ``adaptive`` is what older job
    folders' opening images hold."""
    if source.get("opening") == "adaptive":
        return "automatic channel weights by tissue coverage, CLAHE clip 4 on 8x8 tiles"
    return "the file as read, in gray, unenhanced"


def digest_of(array: np.ndarray) -> str:
    """Eight hex digits of an image's pixels (and its shape)."""
    held = np.ascontiguousarray(np.asarray(array, dtype=np.uint8))
    sha = hashlib.sha256(json.dumps(list(held.shape)).encode())
    sha.update(held.tobytes())
    return sha.hexdigest()[:8]


def _read_png(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return np.asarray(opened.convert("L"), dtype=np.uint8)


def raw_names(ws: Workspace, section_id: str) -> list[str]:
    """The section's raw channels, in file order."""
    return list(ws.channel_names(section_id))


def image_names(ws: Workspace, section: SectionRecord) -> list[str]:
    """Every image of *section* a fit or a picture reads by name: raw channels, then
    ``preprocessed``."""
    raw = raw_names(ws, section.id)
    return [*raw, *([] if PREPROCESSED in raw else [PREPROCESSED])]


def kind_of(ws: Workspace, section: SectionRecord, name: str) -> ImageKind | None:
    """``raw``, ``made`` (``preprocessed``) or None (no such image on the section)."""
    if name in raw_names(ws, section.id):
        return RAW
    if name == PREPROCESSED:
        return MADE
    return None


def _working_size(ws: Workspace, section_id: str) -> tuple[int, int]:
    return ws.working_size(section_id)[0]


def _resolved_file(ws: Workspace, entry: ImageRef) -> Path:
    path = Path(entry.file)
    if path.is_absolute():
        return path
    folder = getattr(ws, "job_folder", None)
    if not folder:
        raise ValueError(
            "a made section image is read from the job folder, and this workspace has none"
        )
    return Path(folder) / path


_CACHE_LOCK = threading.Lock()


def _cached(ws: Workspace, key: tuple[str, str], make: Callable[[], np.ndarray]) -> np.ndarray:
    """*key*'s plane from the workspace cache, least recently used out past a memory-scaled size."""
    cache = ws.image_cache
    with _CACHE_LOCK:
        held: np.ndarray | None = cache.get(key)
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
            f"{section_id} has no raw channel {name!r}; its channels: {', '.join(map(str, names))}"
        )
    size = _working_size(ws, section_id)

    def plane() -> np.ndarray:
        image = Image.fromarray(np.asarray(planes[list(names).index(name)], dtype=np.uint8))
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8)

    return _cached(ws, (section_id, f"raw:{name}"), plane)


def colour_file(ws: Workspace, section_id: str) -> bool:
    """Whether the section's file is one colour page (raw channels red, green and blue)."""
    names = ws.channel_names(section_id)
    return names == RGB_CHANNEL_NAMES and page_count(ws.image_path(section_id)) == 1


def opening_plane(ws: Workspace, section_id: str) -> np.ndarray:
    """``preprocessed``: a colour file's luminance (PIL's ``L``), else its first raw channel;
    uint8, unoriented, at the working copy's size."""
    names = raw_names(ws, section_id)
    if not colour_file(ws, section_id):
        return raw_plane(ws, section_id, names[0])

    def luminance() -> np.ndarray:
        planes = [Image.fromarray(raw_plane(ws, section_id, name)) for name in names]
        return np.asarray(Image.merge("RGB", planes).convert("L"), dtype=np.uint8)

    return _cached(ws, (section_id, "opening"), luminance)


def entry_of(section: SectionRecord, name: str) -> ImageRef | None:
    """The entry of image *name* an older job folder holds (None: ``preprocessed`` is
    computed)."""
    return section.images.get(name)


def plane_of(
    ws: Workspace,
    section_id: str,
    images: Mapping[str, ImageRef],
    name: str,
) -> np.ndarray:
    """Section image *name* at the working copy's size (uint8 ``(H, W)``, unoriented).

    A raw plane, the file of an older folder's entry, or ``preprocessed`` computed.
    ``ValueError`` naming the images for any other name.
    """
    if name in raw_names(ws, section_id):
        return raw_plane(ws, section_id, name)
    entry = images.get(name)
    if entry is None and name == PREPROCESSED:
        return opening_plane(ws, section_id)
    if entry is None:
        raise ValueError(
            f"{section_id} has no section image {name!r}; its images: "
            f"{', '.join([*raw_names(ws, section_id), PREPROCESSED])}"
        )
    path = _resolved_file(ws, entry)
    return _cached(ws, (section_id, f"file:{entry.file}:{entry.digest}"), lambda: _read_png(path))


def image_plane(ws: Workspace, section: SectionRecord, name: str) -> np.ndarray:
    """:func:`plane_of` for a section."""
    return plane_of(ws, section.id, section.images, name)


@dataclass(frozen=True, eq=False)
class ImageView:
    """One section image as a fit reads it: its uint8 pixels and what names it."""

    name: str
    kind: ImageKind
    array: np.ndarray
    digest: str | None
    file: str | None
    source: dict[str, Any] | None

    def payload(self) -> dict[str, Any]:
        """``{name, kind, file, digest}``: a fit reply's ``inputs.section_image``."""
        return {"name": self.name, "kind": self.kind, "file": self.file, "digest": self.digest}


def read_image(ws: Workspace, section: SectionRecord, name: str) -> ImageView:
    """Section image *name* of *section* (``ValueError`` for a name it lacks)."""
    kind = kind_of(ws, section, name)
    if kind is None:
        raise ValueError(
            f"{section.id} has no section image {name!r}; its images: "
            f"{', '.join(image_names(ws, section))}"
        )
    array = image_plane(ws, section, name)
    if kind == RAW:
        return ImageView(
            name=name, kind=RAW, array=array, digest=None, file=section.id, source=None
        )
    entry = entry_of(section, name)
    if entry is None:
        return ImageView(
            name=name,
            kind=MADE,
            array=array,
            digest=digest_of(array),
            file=None,
            source=OPENING_SOURCE,
        )
    return ImageView(
        name=name,
        kind=MADE,
        array=array,
        digest=entry.digest,
        file=entry.file,
        source=dict(entry.source),
    )


def identity(ws: Workspace, section: SectionRecord, name: str) -> dict[str, Any]:
    """``{name, kind, digest}`` naming the image a fit reads, for its cache key and record."""
    view = read_image(ws, section, name)
    return {"name": name, "kind": view.kind, "digest": view.digest}


__all__ = [
    "IMAGE_CACHE_BASE",
    "MADE",
    "OPENING_SOURCE",
    "PREPROCESSED",
    "RAW",
    "ImageKind",
    "ImageView",
    "PREPROCESSED_LOOK",
    "Channels",
    "FileColours",
    "OneImage",
    "SectionLook",
    "digest_of",
    "entry_of",
    "identity",
    "image_names",
    "image_plane",
    "kind_of",
    "colour_file",
    "opening_plane",
    "opening_words",
    "plane_of",
    "raw_names",
    "raw_plane",
    "read_image",
]
