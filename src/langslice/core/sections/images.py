"""Section images: the named grayscale pictures of a section that ``look`` and every fit read.

A raw image is a plane of the image file, never edited. A made image is
produced from the section's others by a recipe or handed in by a script, and
saved as an unoriented 8-bit gray PNG at the working copy's size with an entry
in ``SectionRecord.images``. Files are never deleted: undo hides the entry, and a
name made again with other pixels gets a new file. ``preprocessed`` is written
for every section when the job opens and is the default of every picture and fit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.jsonable import JsonObject
from langslice.core.sections.cells import DENSITY, cell_plane
from langslice.core.sections.reading import (
    AUTO_CLAHE_CLIP,
    AUTO_CLAHE_TILE,
    ITK_THREADS,
    adaptive_preprocess,
    coverage_weights,
    custom_appearance,
    decoded_pixels,
    n4_correct,
)
from langslice.core.stack.images import ImageRef
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import ImageSettings, Workspace
from langslice.runtime.files import atomic_file
from langslice.runtime.machine import (
    GIB,
    free_memory_gib,
    global_threads,
    io_threads,
    memory_scaled,
    simpleitk_threader,
)

logger = logging.getLogger(__name__)

PREPROCESSED = "preprocessed"
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
MAX_NAME = 32
RAW, MADE = "raw", "made"
DEFAULT_CLAHE_CLIP = AUTO_CLAHE_CLIP
DEFAULT_CLAHE_TILES = AUTO_CLAHE_TILE[0]
MAX_CLAHE_CLIP = 40.0
MAX_CLAHE_TILES = 32
MIN_GAMMA, MAX_GAMMA = 0.1, 10.0
AUTO = "auto"
PNG_COMPRESS_LEVEL = 3
IMAGE_CACHE_BASE = 64
MIN_CELL_KERNEL_UM, MAX_CELL_KERNEL_UM = 2.0, 1000.0
CELL_CLAHE_CLIP = 0.0

SectionLook = dict[str, Any] | None


class ImageLayout(Protocol):
    folder: Path

    def images_dir(self, section_id: str) -> Path: ...

    def relative(self, path: str | Path) -> str: ...


def validate_recipe(
    *,
    weights: Mapping[str, float] | str | None = None,
    clahe_clip: float | None = None,
    clahe_tiles: int = DEFAULT_CLAHE_TILES,
    n4: bool = False,
    contrast: Iterable[float] | None = None,
    gamma: float | None = None,
    invert: bool = False,
    cells: Mapping[str, float] | None = None,
    cell_kernel_um: float | None = None,
) -> dict[str, Any]:
    """One recipe as stored, or ``ValueError`` naming what is wrong.

    *weights* ``{image name: weight}``; empty, None or ``"auto"`` is automatic
    (each raw channel by its squared tissue coverage). *cells* ``{cell channel:
    weight}`` blends the job's cell maps instead of section images: each
    channel's density, a Gaussian of *cell_kernel_um* around each cell, is one
    source; it takes no image *weights* and no *n4*. *clahe_clip* None is the
    source's default: 4 for section images, none for cells (CLAHE turns a
    smooth density into speckle). *contrast* ``[lo, hi]`` (fractions 0 to 1),
    *gamma* (1 or 0 linear) and *invert* run after the blend.
    """
    held: dict[str, float] | str = AUTO
    if weights and weights != AUTO:
        if not isinstance(weights, Mapping):
            raise ValueError("weights must be {image name: number}")
        try:
            held = {str(name): float(value) for name, value in weights.items()}
        except (TypeError, ValueError):
            raise ValueError("weights must be numbers") from None
        if any(not math.isfinite(value) or value < 0 for value in held.values()):
            raise ValueError("weights must be finite and non-negative")
        if sum(held.values()) <= 0:
            raise ValueError("at least one weight must be above zero")
    try:
        clip = float(
            clahe_clip
            if clahe_clip is not None
            else (CELL_CLAHE_CLIP if cells else DEFAULT_CLAHE_CLIP)
        )
        tiles = int(clahe_tiles)
    except (TypeError, ValueError):
        raise ValueError("clahe_clip must be a number and clahe_tiles an integer") from None
    if not math.isfinite(clip) or not 0.0 <= clip <= MAX_CLAHE_CLIP:
        raise ValueError(f"clahe_clip must be from 0 (none) to {MAX_CLAHE_CLIP:g}")
    if not 1 <= tiles <= MAX_CLAHE_TILES:
        raise ValueError(f"clahe_tiles must be from 1 to {MAX_CLAHE_TILES}")
    if {type(n4), type(invert)} != {bool}:
        raise ValueError("n4 and invert must be true or false")
    limits: list[float] | None = None
    given = list(contrast) if contrast is not None else []
    if given:
        try:
            limits = [float(value) for value in given]
        except (TypeError, ValueError):
            raise ValueError("contrast must be two numbers") from None
        if (
            len(limits) != 2
            or not all(math.isfinite(v) for v in limits)
            or not 0.0 <= limits[0] < limits[1] <= 1.0
        ):
            raise ValueError(
                "contrast is [low, high] with 0 <= low < high <= 1 (fractions of the blended image)"
            )
    power: float | None = None
    if gamma:
        try:
            power = float(gamma)
        except (TypeError, ValueError):
            raise ValueError("gamma must be a number") from None
        if not math.isfinite(power) or not MIN_GAMMA <= power <= MAX_GAMMA:
            raise ValueError(f"gamma must be from {MIN_GAMMA:g} to {MAX_GAMMA:g}")
        if power == 1.0:
            power = None
    recipe: dict[str, Any] = {
        "weights": held,
        "clahe_clip": clip,
        "clahe_tiles": tiles,
        "n4": n4,
        "contrast": limits,
        "gamma": power,
        "invert": invert,
    }
    if cells:
        recipe.update(_cell_sources(cells, cell_kernel_um, held, n4))
    elif cell_kernel_um is not None:
        raise ValueError("cell_kernel_um applies to an image made from cells")
    return recipe


def _cell_sources(
    cells: Mapping[str, float],
    kernel_um: float | None,
    weights: Mapping[str, float] | str,
    n4: bool,
) -> dict[str, Any]:
    """A recipe's cell sources, checked: ``{"cells": {channel: weight}, "cell_kernel_um"}``."""
    if not isinstance(cells, Mapping):
        raise ValueError("cells must be {cell channel: number}")
    if weights != AUTO or n4:
        raise ValueError(
            "an image made from cells takes no image weights and no n4; make it, then blend "
            "it with other images in another make_image call"
        )
    try:
        held = {str(name): float(value) for name, value in cells.items()}
        kernel = DENSITY.blur_um if kernel_um is None else float(kernel_um)
    except (TypeError, ValueError):
        raise ValueError("cells' weights and cell_kernel_um must be numbers") from None
    if any(not math.isfinite(value) or value < 0 for value in held.values()):
        raise ValueError("cells' weights must be finite and non-negative")
    if sum(held.values()) <= 0:
        raise ValueError("at least one cell channel's weight must be above zero")
    if not math.isfinite(kernel) or not MIN_CELL_KERNEL_UM <= kernel <= MAX_CELL_KERNEL_UM:
        raise ValueError(
            f"cell_kernel_um must be from {MIN_CELL_KERNEL_UM:g} to {MAX_CELL_KERNEL_UM:g}"
        )
    return {"cells": held, "cell_kernel_um": kernel}


OPENING_RECIPE: dict[str, Any] = validate_recipe()


def recipe_words(recipe: Mapping[str, Any]) -> str:
    """A recipe in a caption's words: ``weights auto, CLAHE 4 on 8x8 tiles, N4``."""
    held = recipe.get("weights")
    weights = (
        AUTO
        if not isinstance(held, Mapping)
        else ", ".join(f"{name} {value:g}" for name, value in held.items())
    )
    clip = float(recipe.get("clahe_clip", 0.0))
    tiles = int(recipe.get("clahe_tiles", DEFAULT_CLAHE_TILES))
    cells = recipe.get("cells")
    if isinstance(cells, Mapping):
        named = ", ".join(f"{name} {value:g}" for name, value in cells.items())
        weights = f"cells {named} at {float(recipe['cell_kernel_um']):g} um"
    parts = [
        weights if isinstance(cells, Mapping) else f"weights {weights}",
        f"CLAHE {clip:g} on {tiles}x{tiles} tiles" if clip else "no CLAHE",
    ]
    if recipe.get("n4"):
        parts.append("N4")
    if recipe.get("denoise"):
        parts.append("denoise")
    if recipe.get("contrast"):
        low, high = recipe["contrast"]
        parts.append(f"contrast {low:g}-{high:g}")
    if recipe.get("gamma"):
        parts.append(f"gamma {recipe['gamma']:g}")
    if recipe.get("invert"):
        parts.append("inverted")
    return ", ".join(parts)


def compact_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """*recipe* without its steps that do nothing (``status``'s form)."""
    out: dict[str, Any] = {
        "weights": recipe.get("weights", AUTO),
        "clahe_clip": recipe.get("clahe_clip"),
        "clahe_tiles": recipe.get("clahe_tiles"),
    }
    for key in ("cells", "cell_kernel_um", "n4", "denoise", "contrast", "gamma", "invert"):
        if recipe.get(key):
            out[key] = recipe[key]
    return out


def opening_source(settings: ImageSettings) -> dict[str, Any]:
    """The ``source`` of the opening ``preprocessed`` entry for a job of *settings*."""
    if settings.preprocess == "auto":
        return {"opening": "adaptive"}
    return {"opening": "plain"}


def opening_words(source: Mapping[str, Any]) -> str:
    """What an opening image is, in the job statement's words."""
    kind = source.get("opening")
    if kind == "adaptive":
        return "automatic channel weights by tissue coverage, CLAHE clip 4 on 8x8 tiles"
    if kind == "host":
        return (
            "the host's automatic blend: channel weights by tissue coverage, "
            "CLAHE clip 4 on 8x8 tiles"
        )
    return "the file as read, in gray, unenhanced"


def opening_render(ws: Workspace, section_id: str) -> Image.Image:
    """The opening ``preprocessed`` image: unoriented 8-bit gray at the working copy's size."""
    source, _factor = ws.working_source(section_id)
    image = source
    settings = ws.settings
    if settings.preprocess == "auto":
        image = adaptive_preprocess(source)
    return image.convert("L")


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


def write_image(
    layout: ImageLayout,
    section: SectionRecord,
    name: str,
    array: np.ndarray,
    source: JsonObject,
    *,
    extra: JsonObject | None = None,
) -> ImageRef:
    """:func:`write_file`, the entry set as ``section.images[name]``."""
    entry = write_file(layout, section.id, name, array, source, extra=extra)
    section.images[name] = entry
    return entry


def raw_names(ws: Workspace, section_id: str) -> list[str]:
    """The section's raw channels, in file order."""
    return list(ws.channel_names(section_id))


def image_names(ws: Workspace, section: SectionRecord) -> list[str]:
    """Every image of *section*: raw channels, ``preprocessed``, then the made ones in order."""
    raw = raw_names(ws, section.id)
    made = [PREPROCESSED, *(name for name in section.images if name != PREPROCESSED)]
    return [*raw, *(name for name in made if name not in raw)]


def kind_of(ws: Workspace, section: SectionRecord, name: str) -> str | None:
    """``raw``, ``made`` or None (no such image on the section)."""
    if name in raw_names(ws, section.id):
        return RAW
    if name == PREPROCESSED or name in section.images:
        return MADE
    return None


def _working_size(ws: Workspace, section_id: str) -> tuple[int, int]:
    return ws.working_source(section_id)[0].size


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
    """The made image *name*'s entry (None for ``preprocessed`` is the opening image itself)."""
    return section.images.get(name)


def plane_of(
    ws: Workspace,
    section_id: str,
    images: Mapping[str, ImageRef],
    name: str,
) -> np.ndarray:
    """Section image *name* at the working copy's size (uint8 ``(H, W)``, unoriented).

    A raw plane, or a made image's file (``preprocessed`` without an entry is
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
            f"{', '.join([*raw_names(ws, section_id), PREPROCESSED, *images])}"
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
            source=opening_source(ws.settings),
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


def _tone(values: np.ndarray, recipe: Mapping[str, Any]) -> np.ndarray:
    limits, gamma, invert = recipe.get("contrast"), recipe.get("gamma"), recipe.get("invert")
    if not limits and not gamma and not invert:
        return values
    out = values.astype(np.float32) / 255.0
    if limits:
        low, high = float(limits[0]), float(limits[1])
        out = np.clip((out - low) / (high - low), 0.0, 1.0)
    if gamma:
        out = np.power(out, float(gamma))
    if invert:
        out = 1.0 - out
    return np.rint(out * 255.0).astype(np.uint8)


def sources_of(
    ws: Workspace,
    section_id: str,
    images: Mapping[str, ImageRef],
    recipe: Mapping[str, Any],
) -> tuple[list[str], list[float] | None]:
    """``(source names, weights)`` *recipe* blends.

    Automatic weights give every raw channel and weights None; explicit ones
    the images weighted above zero. ``ValueError`` when a source is no image
    of the section.
    """
    held = recipe.get("weights")
    if not isinstance(held, Mapping):
        return raw_names(ws, section_id), None
    known = [*raw_names(ws, section_id), PREPROCESSED, *images]
    missing = [name for name, value in held.items() if value > 0 and name not in known]
    if missing:
        raise ValueError(
            f"{section_id} has no section image {', '.join(map(repr, missing))}; "
            f"its images: {', '.join(dict.fromkeys(known))}"
        )
    used = [(str(name), float(value)) for name, value in held.items() if value > 0]
    return [name for name, _v in used], [value for _n, value in used]


Enhance = Callable[[list[np.ndarray]], list[np.ndarray]]


def n4_here(planes: list[np.ndarray]) -> list[np.ndarray]:
    """Correct 8-bit *planes* with N4 in this process, in turn, on ``ITK_THREADS`` threads."""
    with global_threads(simpleitk_threader(), ITK_THREADS):
        return [n4_correct(plane) for plane in planes]


def n4_plane(plane: np.ndarray) -> np.ndarray:
    """Correct one 8-bit plane with N4: a worker process's task."""
    with global_threads(simpleitk_threader(), ITK_THREADS):
        return n4_correct(plane)


def make(
    ws: Workspace,
    section_id: str,
    images: Mapping[str, ImageRef],
    recipe: Mapping[str, Any],
    *,
    enhance: Enhance = n4_here,
    section_ids: Sequence[str] = (),
) -> tuple[np.ndarray, dict[str, float]]:
    """*recipe* drawn on the section's working copy: ``(uint8 (H, W), the weights used by name)``.

    The sources are section images, or with ``cells`` in the recipe the
    section's cell density of each channel (*section_ids*, every section of
    the stack, match a folder's files to sections by name). Each source gets N4
    and CLAHE; then the weighted blend, brightened to a mid-gray tissue mean;
    then contrast, gamma, invert. *enhance* runs N4 on the sources weighted
    above zero.
    """
    cells = recipe.get("cells")
    if isinstance(cells, Mapping):
        given = cast("Mapping[str, float]", cells)
        used_cells = {str(name): float(value) for name, value in given.items() if value > 0}
        names: list[str] = list(used_cells)
        weights: list[float] | None = list(used_cells.values())
        kernel = float(recipe["cell_kernel_um"])
        ids = list(section_ids) or [section_id]
        planes = [cell_plane(ws, name, section_id, ids, kernel) for name in names]
    else:
        names, weights = sources_of(ws, section_id, images, recipe)
        planes = [plane_of(ws, section_id, images, name) for name in names]
    used = list(weights) if weights is not None else coverage_weights(planes)
    if recipe["n4"]:
        chosen = [index for index, weight in enumerate(used) if weight > 0]
        sources = [planes[index] for index in chosen]
        for index, plane in zip(chosen, enhance(sources), strict=True):
            planes[index] = plane
    blended = custom_appearance(
        planes,
        channel_weights=used,
        clahe_clip=float(recipe["clahe_clip"]),
        clahe_tiles=int(recipe["clahe_tiles"]),
    )
    values = np.asarray(blended, dtype=np.uint8)[..., 0]
    total = float(sum(used)) or 1.0
    return _tone(values, recipe), {
        name: round(value / total, 4) for name, value in zip(names, used, strict=True)
    }


def opening_entry(ws: Workspace, layout: ImageLayout, section_id: str) -> ImageRef:
    """Write the opening ``preprocessed`` image of one section and return its entry."""
    array = np.asarray(opening_render(ws, section_id), dtype=np.uint8)
    source = opening_source(ws.settings)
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
    """Give each section of *state* lacking ``preprocessed`` its opening image, outside undo.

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


def describe_source(
    entry: ImageRef | None, settings: ImageSettings | None = None
) -> dict[str, Any]:
    """An entry's source as ``status`` gives it: a recipe, a script's note or the opening recipe."""
    given: Mapping[str, Any] = {}
    if entry is not None:
        given = entry.source
    if not given and settings is not None:
        given = opening_source(settings)
    source = dict(given)
    if "recipe" in source:
        return compact_recipe(source["recipe"])
    if "script" in source:
        return {"script": str(source["script"])}
    if source.get("opening") == "adaptive":
        return {**compact_recipe(OPENING_RECIPE), "made": "when the job opened"}
    return {"opening": opening_words(source), "made": "when the job opened"}


def summary(state: Stack, settings: ImageSettings) -> dict[str, Any]:
    """The made images of the stack for ``status``: each name with its source.

    A source not shared by every section holding it is the most common one with
    ``varies`` (the sections that differ, with theirs). ``only`` lists the
    sections holding it when fewer than half do, else ``except`` those without.
    """
    records = sorted(state.slices, key=lambda section: section.index_original)
    names = list(
        dict.fromkeys([PREPROCESSED, *(name for section in records for name in section.images)])
    )
    out: dict[str, Any] = {}
    for name in names:
        held = {
            section.id: describe_source(section.images.get(name), settings)
            for section in records
            if name in section.images or name == PREPROCESSED
        }
        if not held:
            continue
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
        lacking = [section.id for section in records if section.id not in held]
        if lacking:
            if len(held) < len(records) / 2:
                row["only"] = list(held)
            else:
                row["except"] = lacking
        out[name] = row
    return out


__all__ = [
    "AUTO",
    "DEFAULT_CLAHE_CLIP",
    "DEFAULT_CLAHE_TILES",
    "ImageLayout",
    "ImageView",
    "SectionLook",
    "MADE",
    "OPENING_RECIPE",
    "PREPROCESSED",
    "RAW",
    "compact_recipe",
    "describe_source",
    "digest_of",
    "ensure_opening",
    "entry_of",
    "identity",
    "image_names",
    "image_plane",
    "images_digest",
    "kind_of",
    "make",
    "opening_entry",
    "opening_render",
    "opening_source",
    "opening_words",
    "plane_of",
    "raw_names",
    "raw_plane",
    "read_image",
    "recipe_words",
    "sources_of",
    "summary",
    "validate_recipe",
    "write_file",
    "write_image",
]
