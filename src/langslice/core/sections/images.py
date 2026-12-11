"""Section images: the named grayscale pictures of a section that ``look``
draws and every fit reads.

One noun, two kinds, one namespace per section:

- **raw**: a plane of the image file (``red``/``green``/``blue``, ``gray``,
  ``DAPI``, ``ch2``...), never edited
  (:meth:`langslice.core.workspace.Workspace.section_channels`);
- **made**: an image produced from the section's other images by a recipe
  (``make_image``, :func:`validate_recipe` and :func:`make`) or handed in by a
  script (``job.context.writes.add_image``), saved as a file
  ``sections/<stem>/images/<name>.png`` (8-bit gray, the working copy's size,
  unoriented: the quarter turn and flip are applied where it is drawn) with an
  entry in ``Section.images``
  (an :class:`~langslice.core.stack.images.ImageRef`).

An entry is ``{"source": {...}, "file": <relative to the job folder>,
"digest": <8 hex of its pixels>, "made": <ISO time>}`` and, for a recipe whose
weights are automatic, ``"weights_used"``. ``source`` is ``{"recipe": recipe}``,
``{"script": note}`` or ``{"opening": ...}``. Files are never deleted: undo
hides the entry, and a name made again with other pixels gets a new file
(``<name>.2.png``, ...), so an undone state still finds its own.

``preprocessed`` is the made image LangSlice writes for every section when the
job is created (:func:`opening_entry`, ``{"opening": "adaptive"}``: the
automatic path, :func:`langslice.core.sections.reading.adaptive_preprocess`;
``{"opening": "host", "settings": ...}``: a host's channel blend; ``{"opening":
"plain"}``: the working copy as read, in gray, for a job that preprocesses
nothing), computed once at the working copy's size. It is the image every
picture that names no image draws and every fit's default. Every made image,
the opening one included, is read from its file by every reader (fits,
``look``, zooms, masks), resized to the size that reader works at,
so the file and its digest are exactly what a reader read.

Geometry never depends on an image's pixels: every image is held at the working
copy's size and drawn at the same render size, and calibration comes from the
file, the host or the atlas width
(:func:`langslice.core.fits.affine.calibrate`).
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

from langslice.core.jsonable import JsonObject
from langslice.core.sections.cells import DENSITY, cell_plane
from langslice.core.sections.reading import (
    AUTO_CLAHE_CLIP,
    AUTO_CLAHE_TILE,
    ITK_THREADS,
    adaptive_preprocess,
    coverage_weights,
    custom_appearance,
    enhance_plane,
)
from langslice.core.stack.images import ImageRef
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.core.workspace import ImageSettings, Workspace
from langslice.runtime.files import atomic_file
from langslice.runtime.machine import global_threads, io_threads, memory_scaled, simpleitk_threader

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

Look = dict[str, Any] | None


class ImageLayout(Protocol):
    """The part of the job's layout an image file needs (``job.layout.JobLayout``)."""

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
    weight}`` blends the job's cell maps instead of section images
    (:mod:`langslice.core.sections.cells`): each channel's density, a Gaussian
    of *cell_kernel_um* around each cell, is one source; it takes no image
    *weights* and no *n4*, and is stored with its ``cells`` and
    ``cell_kernel_um`` (a recipe without cells stores neither). *clahe_clip*
    None is the source's default: 4 for section images, none for cells (a cell
    density is smooth already, and CLAHE turns it into speckle). *contrast*
    ``[lo, hi]`` (fractions 0 to 1 of the blended image) and *gamma* (1 or 0
    linear) and *invert* run after the blend.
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
    """How a job of *settings* makes ``preprocessed`` when it opens.

    The value is the opening image entry's ``source``.
    """
    host = settings.host_preprocessing
    if host is not None:
        return {"opening": "host", "settings": dict(host)}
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
    """The opening ``preprocessed`` image, unoriented, 8-bit gray, at the working
    copy's size: the automatic path
    (:func:`~langslice.core.sections.reading.adaptive_preprocess`)
    on the working copy (a host's blend is the working copy itself; a job that
    preprocesses nothing has the copy in gray)."""
    source, _factor = ws.working_source(section_id)
    image = source
    settings = ws.settings
    if settings.preprocess == "auto" and settings.host_preprocessing is None:
        image = adaptive_preprocess(source)
    return image.convert("L")


def is_opening(entry: ImageRef | None) -> bool:
    """Whether *entry* (None: no entry, the opening is implied) is an opening image."""
    return entry is None or "opening" in entry.source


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
    """Where *name* with pixels of *digest* goes: an existing file of the name
    holding those pixels (True: nothing to write), else the next free one."""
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
    """Save *array* (``(H, W)`` uint8) as image *name* of the section and return
    its entry (not set anywhere). A file of the name with the same pixels is
    reused; another is never overwritten. *extra* is what else its maker
    records (the weights a recipe used)."""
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
    section: Section,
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
    return [str(name) for name in ws.section_channels(section_id)[0]]


def image_names(ws: Workspace, section: Section) -> list[str]:
    """Every section image of *section*: its raw channels, then ``preprocessed``,
    then the images made since (in the order they were made)."""
    raw = raw_names(ws, section.id)
    made = [PREPROCESSED, *(name for name in section.images if name != PREPROCESSED)]
    return [*raw, *(name for name in made if name not in raw)]


def kind_of(ws: Workspace, section: Section, name: str) -> str | None:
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
    """*key*'s plane from the workspace's cache, least recently used out past
    :data:`IMAGE_CACHE_BASE` planes times the machine's memory steps
    (:func:`~langslice.runtime.machine.memory_scaled`)."""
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


def entry_of(section: Section, name: str) -> ImageRef | None:
    """The made image *name*'s entry (None: none, which for ``preprocessed`` is
    the opening image itself)."""
    return section.images.get(name)


def plane_of(
    ws: Workspace,
    section_id: str,
    images: Mapping[str, ImageRef],
    name: str,
) -> np.ndarray:
    """Section image *name* at the working copy's size (uint8 ``(H, W)``,
    unoriented): a raw plane, or a made image's file (``preprocessed`` without
    an entry, a workspace with no job: the opening image made in memory).
    ``ValueError`` naming the
    images for any other name."""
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


def image_plane(ws: Workspace, section: Section, name: str) -> np.ndarray:
    """:func:`plane_of` for a section."""
    return plane_of(ws, section.id, section.images, name)


@dataclass(frozen=True, eq=False)
class ImageView:
    """One section image as a fit reads it: its pixels at the working copy's
    size (uint8, unoriented) and what names it."""

    name: str
    kind: str
    array: np.ndarray
    digest: str | None
    file: str | None
    source: dict[str, Any] | None

    def payload(self) -> dict[str, Any]:
        """``{name, kind, file, digest}``: a fit reply's ``inputs.section_image``."""
        return {"name": self.name, "kind": self.kind, "file": self.file, "digest": self.digest}


def read_image(ws: Workspace, section: Section, name: str) -> ImageView:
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


def identity(ws: Workspace, section: Section, name: str) -> dict[str, Any]:
    """What names the image a fit reads, for its cache key and record:
    ``{name, kind, digest}`` (a raw channel's digest is the file's name)."""
    view = read_image(ws, section, name)
    return {"name": name, "kind": view.kind, "digest": view.digest}


def images_digest(section: Section) -> dict[str, str]:
    """``{name: digest}`` of the section's made images: what a long verb
    compares, so remaking an image while it runs makes the section stale."""
    return {name: entry.digest for name, entry in sorted(section.images.items())}


def _tone(values: np.ndarray, recipe: Mapping[str, Any]) -> np.ndarray:
    """The recipe's contrast, gamma and invert steps on a blended uint8 plane."""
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
    """``(source names, weights)`` *recipe* blends on the section: automatic
    weights are every raw channel (weights None, worked out by :func:`make`);
    explicit ones the images weighted above zero. ``ValueError`` when a source
    is no image of the section."""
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
    """Correct *planes* with N4 in this process, in turn (:data:`Enhance`).

    SimpleITK's global thread count is held at ``ITK_THREADS``, so the
    result does not depend on the machine's cores.

    Parameters
    ----------
    planes
        8-bit planes.

    Returns
    -------
    list of numpy.ndarray
        The planes corrected (``reading.enhance_plane``), in order.
    """
    with global_threads(simpleitk_threader(), ITK_THREADS):
        return [enhance_plane(plane, n4=True) for plane in planes]


def n4_plane(plane: np.ndarray) -> np.ndarray:
    """Correct one plane with N4: a worker process's task.

    Parameters
    ----------
    plane
        An 8-bit plane.

    Returns
    -------
    numpy.ndarray
        :func:`langslice.core.sections.reading.enhance_plane`'s plane.
    """
    with global_threads(simpleitk_threader(), ITK_THREADS):
        return enhance_plane(plane, n4=True)


def make(
    ws: Workspace,
    section_id: str,
    images: Mapping[str, ImageRef],
    recipe: Mapping[str, Any],
    *,
    enhance: Enhance = n4_here,
    section_ids: Sequence[str] = (),
) -> tuple[np.ndarray, dict[str, float]]:
    """*recipe* drawn on the section's working copy: ``(uint8 (H, W), the weights
    used by name)``. The sources are section images, or with ``cells`` in the
    recipe the section's cell density of each channel
    (:func:`langslice.core.sections.cells.cell_plane`; *section_ids*, every
    section of the stack, match a folder's files to sections by name). The steps
    on each source: N4, CLAHE; then the weighted blend, brightened to a mid-gray
    tissue mean; then contrast, gamma, invert
    (:func:`langslice.core.sections.reading.custom_appearance`). *enhance*
    runs N4 on the sources weighted above zero."""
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
    """The opening ``preprocessed`` image of one section, written: its entry."""
    array = np.asarray(opening_render(ws, section_id), dtype=np.uint8)
    source = opening_source(ws.settings)
    return write_file(layout, section_id, PREPROCESSED, array, source)


def ensure_opening(ws: Workspace, layout: ImageLayout, state: Stack) -> list[str]:
    """Give every section of *state* without a ``preprocessed`` entry its opening
    image (in place, outside undo); the sections given one. A section whose
    file cannot be read is left without (logged): its pictures say so."""
    missing = [section for section in state.slices if PREPROCESSED not in section.images]
    if not missing:
        return []

    def one(section: Section) -> tuple[Section, ImageRef | None]:
        try:
            return section, opening_entry(ws, layout, section.id)
        except Exception:
            logger.warning("the opening image of %s could not be made", section.id, exc_info=True)
            return section, None

    with ThreadPoolExecutor(max_workers=max(1, min(io_threads(), len(missing)))) as pool:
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
    """An entry's source as ``status`` gives it: a recipe (its steps), a
    script's note, or the opening image's recipe with when it was made."""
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
    """The made images of the stack for ``status``: each name with its source
    when every section holding it shares one (else the most common one and
    ``varies``: the sections that differ, with theirs), and ``only`` (the
    sections holding it, when fewer than half do) or ``except`` (the sections
    without it)."""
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
    "Look",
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
    "is_opening",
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
