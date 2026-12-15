"""A folder's contents for the window's own file browser."""

from __future__ import annotations

import os
import string
import sys
from pathlib import Path
from typing import Any

from langslice.core.sections.cells import TABLE_SUFFIXES
from langslice.core.sections.discovery import IMAGE_EXTENSIONS, natural_key

MAX_ENTRIES = 4000


def roots() -> list[str]:
    """Where a browse may start: the home folder, then each drive (Windows) or ``/``."""
    places = [str(Path.home())]
    if sys.platform == "win32":
        places += [
            f"{letter}:\\" for letter in string.ascii_uppercase if os.path.isdir(f"{letter}:\\")
        ]
    else:
        places.append("/")
    return places


def listing(asked: str) -> dict[str, Any]:
    """Folder *asked* (the home folder when empty): its ``folders``, ``images`` and cell ``tables``,
    ``parent`` and ``roots``, at most :data:`MAX_ENTRIES` entries with ``more`` true when cut."""
    where = Path(os.path.abspath(os.path.expanduser(asked or str(Path.home()))))
    if not where.is_dir():
        raise FileNotFoundError(f"{where} is not a folder")
    folders: list[dict[str, str]] = []
    images: list[dict[str, str]] = []
    tables: list[dict[str, str]] = []
    count = 0
    with os.scandir(where) as entries:
        for entry in entries:
            if entry.name.startswith((".", "$")):
                continue
            count += 1
            if count > MAX_ENTRIES:
                break
            try:
                if entry.is_dir():
                    folders.append({"name": entry.name, "path": entry.path})
                elif os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS:
                    images.append({"name": entry.name, "path": entry.path})
                elif entry.name.lower().endswith(TABLE_SUFFIXES):
                    tables.append({"name": entry.name, "path": entry.path})
            except OSError:
                continue
    parent = where.parent
    return {
        "path": str(where),
        "parent": None if parent == where else str(parent),
        "folders": sorted(folders, key=lambda f: natural_key(f["name"])),
        "images": sorted(images, key=lambda f: natural_key(f["name"])),
        "tables": sorted(tables, key=lambda f: natural_key(f["name"])),
        "more": count > MAX_ENTRIES,
        "roots": roots(),
    }
