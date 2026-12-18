"""Volumes derived from an atlas, kept on disk between processes."""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from langslice.runtime.files import atomic_file, replace_file

logger = logging.getLogger(__name__)

ENV = "LANGSLICE_ATLAS_CACHE"
_OFF = {"", "0", "off", "none", "false", "no"}
_ON = {"1", "on", "true", "yes"}

FORMAT = 1
SCRATCH_SUFFIX = ".tmp"

Allocate = Callable[[tuple[int, ...], Any], np.ndarray]
"""Makes the array a volume is built into, of a shape and a sample type: every value is the
builder's to write."""


@dataclass(frozen=True)
class Room:
    """What keeping a volume takes of the cache's disk and of memory.

    A volume is kept only where the disk has *free_sizes* times its size free, so the cache
    never fills a disk: as much as the volume takes stays free after it. A whole volume is read
    and written *slab_bytes* at a time. A file a process was building when it was stopped stays
    under its temporary name; one not written for *stale_s* seconds is removed by the next
    process that builds a volume of that atlas.
    """

    free_sizes: float = 2.0
    slab_bytes: int = 64 << 20
    stale_s: float = 6 * 3600.0


ROOM = Room()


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


def has_room(folder: Path, size: int) -> bool:
    """Whether the disk of *folder* (or of the nearest folder above it that exists) takes a
    volume of *size* bytes (:class:`Room`); False when the disk cannot be asked."""
    at = folder
    while not at.exists() and at.parent != at:
        at = at.parent
    try:
        free = shutil.disk_usage(at).free
    except OSError:
        return False
    return free >= ROOM.free_sizes * size


def slabs(shape: tuple[int, ...], itemsize: int) -> Iterator[slice]:
    """The whole planes of a volume of *shape* along its first axis, about ``ROOM.slab_bytes``
    of *itemsize*-byte samples at a time, in order."""
    planes = int(shape[0]) if shape else 0
    plane_bytes = max(1, int(np.prod(shape[1:], dtype=np.int64)) * int(itemsize))
    step = max(1, ROOM.slab_bytes // plane_bytes)
    for start in range(0, planes, step):
        yield slice(start, min(start + step, planes))


def filled(
    out: np.ndarray,
    source: np.ndarray,
    through: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """*out* with *source* (of its shape) written into it a slab at a time, each slab passed
    *through* first when that is given."""
    step = max(source.dtype.itemsize, out.dtype.itemsize)
    for rows in slabs(source.shape, step):
        part = source[rows]
        out[rows] = part if through is None else through(part)
    return out


def unique_values(volume: Any) -> np.ndarray:
    """``np.unique(volume)``, read a slab at a time."""
    held = np.asarray(volume)
    found = np.empty(0, dtype=held.dtype)
    for rows in slabs(held.shape, held.dtype.itemsize):
        found = np.union1d(found, held[rows])
    return found


def _remove_older_formats(folder: Path) -> None:
    """Delete the ``format<digits>`` folders beside *folder* other than *folder* itself."""
    parent = folder.parent
    if not parent.is_dir():
        return
    for old in parent.iterdir():
        if old != folder and old.is_dir() and re.fullmatch(r"format\d+", old.name):
            shutil.rmtree(old, ignore_errors=True)
            logger.info("atlas cache: removed %s (an older format)", old)


def _remove_stale(folder: Path) -> None:
    """Delete the temporary files of *folder* no process has written for ``ROOM.stale_s``."""
    for scratch in folder.glob("*" + SCRATCH_SUFFIX):
        try:
            if time.time() - scratch.stat().st_mtime > ROOM.stale_s:
                scratch.unlink()
                logger.info("atlas cache: removed %s (left by a stopped process)", scratch)
        except OSError:
            logger.debug("atlas cache: %s is left as it is", scratch)


def _path(folder: Path, name: str) -> Path:
    return folder / (re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".npy")


def _kept(path: Path) -> np.ndarray | None:
    """The volume kept at *path*, memory-mapped; None when there is none to read."""
    try:
        return np.load(path, mmap_mode="r")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("atlas cache: rebuilding %s (%s)", path, exc)
        return None


def cached_volume(atlas: Any, name: str, build: Callable[[], np.ndarray]) -> np.ndarray:
    """The volume *name* of *atlas*: read memory-mapped from the cache, else
    *build* () and saved there. Read only either way.

    *name* says what the array is (``template_spline3``); the file is written
    under a temporary name and renamed into place, so a reader never sees a
    partial file. A volume the disk has no room for (:func:`has_room`) is not saved.
    """
    folder = atlas_folder(atlas)
    if folder is None:
        return build()
    path = _path(folder, name)
    kept = _kept(path)
    if kept is not None:
        return kept
    array = build()
    if not has_room(folder, int(np.asarray(array).nbytes)):
        logger.warning("atlas cache: no room on the disk of %s for %s", folder, path.name)
        return array
    try:
        if not folder.exists():
            _remove_older_formats(folder)
        with atomic_file(path) as handle:
            np.save(handle, np.ascontiguousarray(array))
    except OSError as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)
        return array
    return np.load(path, mmap_mode="r")


def built_volume(atlas: Any, name: str, build: Callable[[Allocate], np.ndarray]) -> np.ndarray:
    """The volume *name* of *atlas* as :func:`cached_volume` keeps it, built into its file.

    *build* asks its one argument for the array it fills (once, with the volume's shape and
    sample type) and returns that array. With the cache on and room on its disk the array is the
    new file itself, memory-mapped, so a volume larger than memory is built without being held
    there; else it is an array in memory, as *build* would make by itself.
    """
    folder = atlas_folder(atlas)
    if folder is None:
        return build(np.empty)
    path = _path(folder, name)
    kept = _kept(path)
    if kept is not None:
        return kept
    made: list[str] = []

    def allocate(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        if made or not has_room(folder, size):
            return np.empty(shape, dtype)
        try:
            if not folder.exists():
                _remove_older_formats(folder)
                folder.mkdir(parents=True, exist_ok=True)
            _remove_stale(folder)
            handle, scratch = tempfile.mkstemp(dir=folder, suffix=SCRATCH_SUFFIX)
            os.close(handle)
            made.append(scratch)
            return np.lib.format.open_memmap(scratch, mode="w+", dtype=dtype, shape=shape)
        except OSError as exc:
            logger.warning("atlas cache: could not make %s (%s)", path, exc)
            return np.empty(shape, dtype)

    try:
        array = build(allocate)
        if not made or not isinstance(array, np.memmap):
            return array
        array.flush()
        del array
        replace_file(made[0], path)
        made.clear()
    except OSError as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)
        other = _kept(path)
        return build(np.empty) if other is None else other
    finally:
        for scratch in made:
            try:
                os.unlink(scratch)
            except OSError:
                logger.debug("atlas cache: %s is left behind", scratch)
    return np.load(path, mmap_mode="r")


__all__ = [
    "ENV",
    "FORMAT",
    "ROOM",
    "Allocate",
    "Room",
    "atlas_folder",
    "built_volume",
    "cache_root",
    "cached_volume",
    "filled",
    "has_room",
    "slabs",
    "unique_values",
]
