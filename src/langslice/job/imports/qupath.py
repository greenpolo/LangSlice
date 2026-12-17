"""A QuPath project's images (QuPath 0.5 to 0.7): which files, which series, what pixel size.

A QuPath project is a folder holding ``project.qpproj``. Each image of it names its file by
URI, its series of a multi-series file by ``--series`` (Bio-Formats' series number, label and
overview images counted), and, once the person set or QuPath read one, its pixel size in
``metadata.pixelCalibration``: that size is the one LangSlice uses, whatever the file says.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

QUPATH_PROJECT_FILE = "project.qpproj"
MICROMETRE = "\u00b5m"


@dataclass(frozen=True)
class QuPathImage:
    """One image of a QuPath project: its entry id (its folder ``data/<entry_id>``), its name
    in QuPath, its file, the series in that file (None: QuPath's default) and the pixel size
    set in QuPath (None: the file's own)."""

    entry_id: int
    name: str
    path: str
    series: int | None
    pixel_size_um: float | None


@dataclass(frozen=True)
class QuPathProject:
    """A QuPath project's file and the images LangSlice can read, with each image left out
    and why (``{"name", "reason"}``)."""

    file: Path
    images: list[QuPathImage]
    skipped: list[dict[str, str]]


def qupath_project_file(path: str | os.PathLike[str]) -> Path | None:
    """The ``project.qpproj`` *path* is or holds, None when it is neither."""
    where = Path(path)
    if where.name.lower().endswith(".qpproj") and where.is_file():
        return where
    inside = where / QUPATH_PROJECT_FILE
    return inside if where.is_dir() and inside.is_file() else None


def uri_path(uri: str) -> Path | None:
    """The local file a ``file:`` URI names (``file:/C:/a%20b.czi``), None for any other URI."""
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    text = unquote(parsed.path)
    if sys.platform == "win32" and len(text) > 2 and text[0] == "/" and text[2] == ":":
        text = text[1:]
    if parsed.netloc and parsed.netloc != "localhost":
        text = f"//{parsed.netloc}{text}"
    return Path(text)


def _moved(found: Path, previous: str, here: Path) -> Path:
    """*found* again under *here* when the project was moved with its images inside it."""
    if found.exists() or not previous:
        return found
    before = uri_path(previous)
    if before is None:
        return found
    try:
        base = PurePosixPath(before.parent.as_posix())
        inside = PurePosixPath(found.as_posix()).relative_to(base)
    except ValueError:
        return found
    moved = here / Path(*inside.parts)
    return moved if moved.exists() else found


def _series(args: list[Any]) -> int | None:
    for index, value in enumerate(args[:-1]):
        if str(value) in ("--series", "-s"):
            try:
                return int(str(args[index + 1]))
            except ValueError:
                return None
    return None


def _pixel_size(metadata: dict[str, Any]) -> float | None:
    calibration = metadata.get("pixelCalibration")
    if not isinstance(calibration, dict):
        return None
    width = calibration.get("pixelWidth")
    if not isinstance(width, dict) or width.get("unit") != MICROMETRE:
        return None
    value = width.get("value")
    return float(value) if isinstance(value, int | float) and value > 0 else None


def read_qupath_project(path: str | os.PathLike[str]) -> QuPathProject:
    """The images of the QuPath project *path* (its folder or ``project.qpproj``), in its order.

    An image that is not a local file (an OMERO image), was transformed in QuPath (rotated,
    cropped, channels picked) or whose file is missing is left out with its reason.
    ``ValueError`` when *path* holds no readable QuPath project.
    """
    found = qupath_project_file(path)
    if found is None:
        raise ValueError(f"{path} is not a QuPath project (no {QUPATH_PROJECT_FILE})")
    try:
        data = json.loads(found.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{found} cannot be read as a QuPath project: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("images", []), list):
        raise ValueError(f"{found} is not a QuPath project")
    previous = str(data.get("uri") or "")
    images: list[QuPathImage] = []
    skipped: list[dict[str, str]] = []
    for entry in data.get("images", []):
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("imageName") or entry.get("entryID") or "")
        builder = entry.get("serverBuilder")
        if not isinstance(builder, dict) or builder.get("builderType") != "uri":
            skipped.append({"name": name, "reason": "transformed in QuPath"})
            continue
        file = uri_path(str(builder.get("uri") or ""))
        if file is None:
            skipped.append({"name": name, "reason": "not a file on this computer"})
            continue
        file = _moved(file, previous, found.parent)
        if not file.exists():
            skipped.append({"name": name, "reason": f"{file} is missing"})
            continue
        args = builder.get("args")
        metadata = builder.get("metadata")
        images.append(
            QuPathImage(
                entry_id=int(entry.get("entryID") or 0),
                name=name,
                path=str(file),
                series=_series(args if isinstance(args, list) else []),
                pixel_size_um=_pixel_size(metadata if isinstance(metadata, dict) else {}),
            )
        )
    return QuPathProject(found, images, skipped)
