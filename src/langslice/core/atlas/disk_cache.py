"""Volumes derived from an atlas, kept on disk between processes."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from langslice.runtime.files import atomic_file

logger = logging.getLogger(__name__)

ENV = "LANGSLICE_ATLAS_CACHE"
_OFF = {"", "0", "off", "none", "false", "no"}
_ON = {"1", "on", "true", "yes"}

FORMAT = 1

MAX_VOXELS = 500_000_000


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
    if math.prod(int(n) for n in shape) > MAX_VOXELS:
        return None
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{name}_v{version}")
    return root / safe / f"format{FORMAT}"


def _remove_older_formats(folder: Path) -> None:
    """Delete the ``format<digits>`` folders beside *folder* other than *folder* itself."""
    parent = folder.parent
    if not parent.is_dir():
        return
    for old in parent.iterdir():
        if old != folder and old.is_dir() and re.fullmatch(r"format\d+", old.name):
            shutil.rmtree(old, ignore_errors=True)
            logger.info("atlas cache: removed %s (an older format)", old)


def cached_volume(atlas: Any, name: str, build: Callable[[], np.ndarray]) -> np.ndarray:
    """The volume *name* of *atlas*: read memory-mapped from the cache, else
    *build* () and saved there. Read only either way.

    *name* says what the array is (``template_spline3``); the file is written
    under a temporary name and renamed into place, so a reader never sees a
    partial file.
    """
    folder = atlas_folder(atlas)
    if folder is None:
        return build()
    path = folder / (re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".npy")
    try:
        return np.load(path, mmap_mode="r")
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        logger.warning("atlas cache: rebuilding %s (%s)", path, exc)
    array = build()
    try:
        if not folder.exists():
            _remove_older_formats(folder)
        with atomic_file(path) as handle:
            np.save(handle, np.ascontiguousarray(array))
    except OSError as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)
        return array
    return np.load(path, mmap_mode="r")


__all__ = ["ENV", "FORMAT", "MAX_VOXELS", "atlas_folder", "cache_root", "cached_volume"]
