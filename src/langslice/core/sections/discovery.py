"""Discover and naturally sort slice images in a folder."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

_NATURAL_SORT_RE = re.compile(r"(\d+)")

CONTACT_SHEET_FILENAME = "contact_sheet.png"
_GENERATED_NAMES = {CONTACT_SHEET_FILENAME}


def natural_key(path: str) -> list[str | int]:
    """Sort key ordering embedded numbers numerically, by base name."""
    basename = os.path.basename(path).lower()
    parts: list[str | int] = []
    for piece in _NATURAL_SORT_RE.split(basename):
        if piece.isdigit():
            parts.append(int(piece))
        else:
            parts.append(piece)
    return parts


def section_files(folder: str, listed: Mapping[str, str] | None = None) -> dict[str, str]:
    """Each section's image file by name: the job's listed files, else *folder*'s images."""
    if listed:
        return dict(listed)
    return {os.path.basename(path): path for path in discover_slices(folder)}


def discover_slices(folder: str) -> list[str]:
    """Return absolute paths to the image files in *folder*, naturally sorted."""
    hits: list[str] = []
    for entry in os.listdir(folder):
        ext = os.path.splitext(entry)[1].lower()
        if ext in IMAGE_EXTENSIONS and entry not in _GENERATED_NAMES:
            hits.append(os.path.join(folder, entry))
    hits.sort(key=natural_key)
    return hits
