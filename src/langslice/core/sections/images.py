"""Section images: the named grayscale pictures of a section that ``look`` and every fit read.

A raw image is a plane of the image file, never edited. ``preprocessed`` is written for every
section when the job opens, the file as read in gray, as an unoriented 8-bit gray PNG at the
working copy's size with an entry in ``SectionRecord.images``, and is the default of every
picture and fit. Files are never deleted: a name written again with other pixels gets a new
file. Any other entry a job folder holds is read only where a saved picture names it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.jsonable import JsonObject
from langslice.core.sections.reading import decoded_pixels
from langslice.core.stack.images import ImageRef
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.runtime.files import atomic_file
from langslice.runtime.machine import GIB, free_memory_gib, io_threads, memory_scaled

logger = logging.getLogger(__name__)

PREPROCESSED = "preprocessed"
RAW, MADE = "raw", "made"
AUTO = "auto"
PNG_COMPRESS_LEVEL = 3
IMAGE_CACHE_BASE = 64

SectionLook = dict[str, Any] | None


class ImageLayout(Protocol):
    folder: Path

    def images_dir(self, section_id: str) -> Path: ...

    def relative(self, path: str | Path) -> str: ...


def recipe_words(recipe: Mapping[str, Any]) -> str:
    """A made image's stored recipe in a caption's words: ``weights auto, CLAHE 4 on 8x8
    tiles, N4``."""
    held = recipe.get("weights")
    weights = (
        AUTO
        if not isinstance(held, Mapping)
        else ", ".join(f"{name} {value:g}" for name, value in held.items())
    )
    clip = float(recipe.get("clahe_clip", 0.0))
    tiles = recipe.get("clahe_tiles")
    cells = recipe.get("cells")
    if isinstance(cells, Mapping):
        named = ", ".join(f"{name} {value:g}" for name, value in cells.items())
        weights = f"cells {named} at {float(recipe['cell_kernel_um']):g} um"
    parts = [
        weights if isinstance(cells, Mapping) else f"weights {weights}",
        (f"CLAHE {clip:g} on {tiles}x{tiles} tiles" if tiles else f"CLAHE {clip:g}")
        if clip
        else "no CLAHE",
    ]
    if recipe.get("n4"):
        parts.append("N4")
    if recipe.get("contrast"):
        low, high = recipe["contrast"]
        parts.append(f"contrast {low:g}-{high:g}")
    if recipe.get("gamma"):
        parts.append(f"gamma {recipe['gamma']:g}")
    if recipe.get("invert"):
        parts.append("inverted")
    return ", ".join(parts)


OPENING_SOURCE: dict[str, Any] = {"opening": "plain"}
"""The ``source`` of the opening ``preprocessed`` entry."""


def opening_words(source: Mapping[str, Any]) -> str:
    """What an opening image is, in the job statement's words; ``adaptive`` is what jobs
    opened before the opening image was always plain hold."""
    kind = source.get("opening")
    if kind == "adaptive":
        return "automatic channel weights by tissue coverage, CLAHE clip 4 on 8x8 tiles"
    return "the file as read, in gray, unenhanced"


def opening_render(ws: Workspace, section_id: str) -> Image.Image:
    """The opening ``preprocessed`` image: the file as read, unoriented 8-bit gray at the
    working copy's size."""
    source, _factor = ws.working_source(section_id)
    return source.convert("L")


def digest_of(array: np.ndarray) -> str:
    """Eight hex digits of an image's pixels (and its shape)."""
    held = np.ascontiguousarray(np.asarray(array, dtype=np.uint8))
    sha = hashlib.sha256(json.dumps(list(held.shape)).encode())
    sha.update(held.tobytes())
    return sha.hexdigest()[:8]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _read_png(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return np.asarray(opened.convert("L"), dtype=np.uint8)


def _file_for(layout: ImageLayout, section_id: str, name: str, digest: str) -> tuple[Path, bool]:
    """Where *name* with pixels of *digest* goes: its existing file (True), else a free one."""
    folder = layout.images_dir(section_id)
    path = folder / f"{name}.png"
    version = 1
    while path.exists():
        try:
            if digest_of(_read_png(path)) == digest:
                return path, True
        except (OSError, ValueError):
            pass
        version += 1
        path = folder / f"{name}.{version}.png"
    return path, False


def write_file(
    layout: ImageLayout,
    section_id: str,
    name: str,
    array: np.ndarray,
    source: JsonObject,
    *,
    extra: JsonObject | None = None,
) -> ImageRef:
    """Save *array* (``(H, W)`` uint8) as image *name* of the section and return its entry.

    The entry is not set anywhere. A file of the name with the same pixels is
    reused; another is never overwritten. *extra* is what else its maker
    records (the weights a recipe used).
    """
    held = np.ascontiguousarray(np.asarray(array))
    if held.ndim != 2 or held.dtype != np.uint8:
        raise ValueError("a section image is an (H, W) uint8 array")
    digest = digest_of(held)
    path, exists = _file_for(layout, section_id, name, digest)
    if not exists:
        with atomic_file(path) as handle:
            Image.fromarray(held, mode="L").save(
                handle, format="PNG", compress_level=PNG_COMPRESS_LEVEL
            )
    return ImageRef(
        source=dict(source),
        file=layout.relative(path),
        digest=digest,
        made=_now(),
        **(extra or {}),
    )


def raw_names(ws: Workspace, section_id: str) -> list[str]:
    """The section's raw channels, in file order."""
    return list(ws.channel_names(section_id))


def image_names(ws: Workspace, section: SectionRecord) -> list[str]:
    """Every image of *section* a fit or a picture reads by name: raw channels, then
    ``preprocessed``."""
    raw = raw_names(ws, section.id)
    return [*raw, *([] if PREPROCESSED in raw else [PREPROCESSED])]


def kind_of(ws: Workspace, section: SectionRecord, name: str) -> str | None:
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


def entry_of(section: SectionRecord, name: str) -> ImageRef | None:
    """The entry of image *name* in the section's state (None for ``preprocessed`` is the
    opening image itself)."""
    return section.images.get(name)


def plane_of(
    ws: Workspace,
    section_id: str,
    images: Mapping[str, ImageRef],
    name: str,
) -> np.ndarray:
    """Section image *name* at the working copy's size (uint8 ``(H, W)``, unoriented).

    A raw plane, or the file of the image's entry (``preprocessed`` without an entry is
    made in memory). ``ValueError`` naming the images for any other name.
    """
    if name in raw_names(ws, section_id):
        return raw_plane(ws, section_id, name)
    entry = images.get(name)
    if entry is None and name == PREPROCESSED:
        return _cached(
            ws,
            (section_id, "opening"),
            lambda: np.asarray(opening_render(ws, section_id), dtype=np.uint8),
        )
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
    kind: str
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


def images_digest(section: SectionRecord) -> dict[str, str]:
    """``{name: digest}`` of the section's made images, which a long verb compares for staleness."""
    return {name: entry.digest for name, entry in sorted(section.images.items())}


def opening_entry(ws: Workspace, layout: ImageLayout, section_id: str) -> ImageRef:
    """Write the opening ``preprocessed`` image of one section and return its entry."""
    array = np.asarray(opening_render(ws, section_id), dtype=np.uint8)
    source = OPENING_SOURCE
    return write_file(layout, section_id, PREPROCESSED, array, source)


@dataclass(frozen=True)
class OpenedTogether:
    """How many sections' files are opened at once to make their opening images.

    A thread for each core, and no more files than fit in *free_share* of the memory free when
    the opening starts: a file being opened holds about *bytes_per_pixel* for each pixel it
    decodes, the decoded image twice over at four bytes a pixel and what downsampling it takes.
    A folder of small images is opened all at once, and whole-slide scans without a pyramid a
    few at a time, however many cores there are.
    """

    bytes_per_pixel: int = 12
    free_share: float = 0.5


OPENED_TOGETHER = OpenedTogether()


def opened_together(paths: Sequence[str]) -> int:
    """How many of the image files *paths* are opened at once (:class:`OpenedTogether`)."""
    threads = max(1, min(io_threads(), len(paths)))
    free_gib = free_memory_gib()
    if threads < 2 or free_gib is None:
        return threads
    with ThreadPoolExecutor(max_workers=threads) as pool:
        largest = max((pixels or 0 for pixels in pool.map(decoded_pixels, paths)), default=0)
    if not largest:
        return threads
    fit = int(free_gib * GIB * OPENED_TOGETHER.free_share)
    return max(1, min(threads, fit // (OPENED_TOGETHER.bytes_per_pixel * largest)))


def ensure_opening(ws: Workspace, layout: ImageLayout, state: Stack) -> list[str]:
    """Give each section of *state* lacking ``preprocessed`` its opening image.

    Returns the sections given one; an unreadable section is left without (logged).
    """
    missing = [section for section in state.slices if PREPROCESSED not in section.images]
    if not missing:
        return []

    def one(section: SectionRecord) -> tuple[SectionRecord, ImageRef | None]:
        try:
            return section, opening_entry(ws, layout, section.id)
        except IMAGE_FAILURES:
            logger.warning("the opening image of %s could not be made", section.id, exc_info=True)
            return section, None

    together = opened_together([ws.image_path(section.id) for section in missing])
    with ThreadPoolExecutor(max_workers=together) as pool:
        done = list(pool.map(one, missing))
    written: list[str] = []
    for section, entry in done:
        if entry is not None:
            section.images = {PREPROCESSED: entry, **section.images}
            written.append(section.id)
    return written


def describe_source(entry: ImageRef | None) -> dict[str, Any]:
    """An entry's source as ``status`` gives it: a recipe in words, a script's note or the
    opening image."""
    source = dict((entry.source if entry is not None else None) or OPENING_SOURCE)
    if "recipe" in source:
        return {"recipe": recipe_words(source["recipe"])}
    if "script" in source:
        return {"script": str(source["script"])}
    return {"opening": opening_words(source), "made": "when the job opened"}


def summary(state: Stack) -> dict[str, Any]:
    """``preprocessed`` for ``status``: its source, the most common one, with ``varies`` (the
    sections whose source differs, with theirs); empty for a stack with no sections."""
    records = sorted(state.slices, key=lambda section: section.index_original)
    held = {section.id: describe_source(section.images.get(PREPROCESSED)) for section in records}
    if not held:
        return {}
    texts = [json.dumps(value, sort_keys=True) for value in held.values()]
    common = max(texts, key=texts.count)
    row: dict[str, Any] = dict(json.loads(common))
    differ = {
        section: value
        for (section, value), text in zip(held.items(), texts, strict=True)
        if text != common
    }
    if differ:
        row["varies"] = differ
    return {PREPROCESSED: row}


__all__ = [
    "AUTO",
    "ImageLayout",
    "ImageView",
    "SectionLook",
    "MADE",
    "PREPROCESSED",
    "RAW",
    "describe_source",
    "digest_of",
    "ensure_opening",
    "entry_of",
    "identity",
    "image_names",
    "image_plane",
    "images_digest",
    "kind_of",
    "opening_entry",
    "opening_render",
    "OPENING_SOURCE",
    "opening_words",
    "plane_of",
    "raw_names",
    "raw_plane",
    "read_image",
    "recipe_words",
    "summary",
    "write_file",
]
