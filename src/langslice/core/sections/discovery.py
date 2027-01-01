"""Discover and naturally sort slice images in a folder."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

_NATURAL_SORT_RE = re.compile(r"(\d+)")


def natural_key(path: str) -> list[str | int]:
    """Sort key ordering embedded numbers numerically, by base name."""
    pieces = _NATURAL_SORT_RE.split(Path(path).name.lower())
    return [int(piece) if piece.isdigit() else piece for piece in pieces]


def section_files(folder: str, listed: Mapping[str, str] | None = None) -> dict[str, str]:
    """Each section's image file by name: the job's listed files, else *folder*'s images."""
    if listed:
        return dict(listed)
    return {Path(path).name: path for path in discover_slices(folder)}


def discover_slices(folder: str) -> list[str]:
    """Return absolute paths to the image files in *folder*, naturally sorted."""
    found = [
        str(item) for item in Path(folder).iterdir() if item.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(found, key=natural_key)
