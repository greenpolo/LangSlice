"""Volumes derived from an atlas, kept on disk between processes.

Each is a ``.npy`` file in the atlas's folder of the cache, written under a temporary name and
renamed into place, so a reader never sees a partial file, and read back memory-mapped, so every
process on the machine reads the same copy. A volume that cannot be saved is held in memory.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from langslice.runtime.files import atomic_file, replace_file

logger = logging.getLogger(__name__)

ENV = "LANGSLICE_ATLAS_CACHE"
_OFF = {"", "0", "off", "none", "false", "no"}
_ON = {"1", "on", "true", "yes"}

FORMAT = 1
SLAB_BYTES = 64 << 20
"""How much of a whole volume is read or written at a time."""

Allocate = Callable[[tuple[int, ...], Any], np.ndarray]
"""Makes the array a volume is built into, of a shape and a sample type: every value is the
builder's to write."""


def cache_root() -> Path | None:
    """The cache folder, or None when the disk cache is off."""
    value = os.environ.get(ENV)
    if value is None or value.strip().lower() in _ON:
        return Path.home() / ".langslice" / "atlas-cache"
    if value.strip().lower() in _OFF:
        return None
    return Path(value).expanduser()


def atlas_folder(atlas: Any) -> Path | None:
    """This atlas's folder in the cache; None when it is not cached on disk."""
    root = cache_root()
    name = getattr(atlas, "atlas_name", None)
    metadata = getattr(atlas, "metadata", None)
    version = metadata.get("version") if isinstance(metadata, dict) else None
    shape = getattr(atlas, "shape", None)
    if root is None or not name or not version or not shape:
        return None
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{name}_v{version}")
    return root / safe / f"format{FORMAT}"


def slabs(shape: tuple[int, ...], itemsize: int) -> Iterator[slice]:
    """The whole planes of a volume of *shape* along its first axis, about :data:`SLAB_BYTES`
    of *itemsize*-byte samples at a time, in order."""
    planes = int(shape[0]) if shape else 0
    plane_bytes = max(1, int(np.prod(shape[1:], dtype=np.int64)) * int(itemsize))
    step = max(1, SLAB_BYTES // plane_bytes)
    for start in range(0, planes, step):
        yield slice(start, min(start + step, planes))


def unique_values(volume: Any) -> np.ndarray:
    """``np.unique(volume)``, read a slab at a time."""
    held = np.asarray(volume)
    found = np.empty(0, dtype=held.dtype)
    for rows in slabs(held.shape, held.dtype.itemsize):
        found = np.union1d(found, held[rows])
    return found


def _kept(path: Path) -> np.ndarray | None:
    """The volume kept at *path*, memory-mapped; None when there is none to read."""
    try:
        return np.load(path, mmap_mode="r")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("atlas cache: rebuilding %s (%s)", path, exc)
        return None


def _path(atlas: Any, name: str) -> Path | None:
    folder = atlas_folder(atlas)
    return None if folder is None else folder / (re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".npy")


def cached_volume(atlas: Any, name: str, build: Callable[[], np.ndarray]) -> np.ndarray:
    """The volume *name* of *atlas* (``template_spline3``): read from the cache, else *build*
    () and saved there. Read only either way."""
    path = _path(atlas, name)
    kept = None if path is None else _kept(path)
    if kept is not None or path is None:
        return build() if kept is None else kept
    array = build()
    try:
        with atomic_file(path) as handle:
            np.save(handle, np.ascontiguousarray(array))
    except OSError as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)
        return array
    return np.load(path, mmap_mode="r")


def built_volume(atlas: Any, name: str, build: Callable[[Allocate], np.ndarray]) -> np.ndarray:
    """The volume *name* of *atlas* as :func:`cached_volume` keeps it, built into its file.

    *build* asks its one argument for the array it fills (once, with the volume's shape and
    sample type) and returns that array. With the cache on the array is the new file itself,
    memory-mapped, so a volume larger than memory is built without being held there; else it is
    an array in memory.
    """
    path = _path(atlas, name)
    kept = None if path is None else _kept(path)
    if kept is not None or path is None:
        return build(np.empty) if kept is None else kept
    scratch: list[str] = []

    def allocate(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, made = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        os.close(handle)
        scratch.append(made)
        return np.lib.format.open_memmap(made, mode="w+", dtype=dtype, shape=shape)

    try:
        array = build(allocate)
        if not scratch or not isinstance(array, np.memmap):
            return array
        array.flush()
        del array
        replace_file(scratch.pop(), path)
    except OSError as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)
        return build(np.empty)
    finally:
        for made in scratch:
            with contextlib.suppress(OSError):
                os.unlink(made)
    return np.load(path, mmap_mode="r")
