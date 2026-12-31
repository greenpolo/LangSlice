"""A QuPath project's images (QuPath 0.5 to 0.7): its folder holds ``project.qpproj``, which
names each image's file by URI, its series by ``--series`` (Bio-Formats' number) and, once set,
its pixel size (``metadata.pixelCalibration``), which LangSlice uses over the file's own."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from pydantic import JsonValue, ValidationError

from langslice.job.imports.readers import JSON_OBJECT

QUPATH_PROJECT_FILE = "project.qpproj"
MICROMETRE = "\u00b5m"


@dataclass(frozen=True)
class QuPathImage:
    """One image of a QuPath project: its entry id (its folder ``data/<entry_id>``), its name,
    its file, the series in that file (None: QuPath's default) and the pixel size set in QuPath
    (None: the file's own)."""

    entry_id: int
    name: str
    path: str
    series: int | None
    pixel_size_um: float | None


@dataclass(frozen=True)
class QuPathProject:
    """A QuPath project's file, the images LangSlice can read, and each left out and why."""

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
    before = uri_path(previous) if previous and not found.exists() else None
    if before is None:
        return found
    try:
        inside = PurePosixPath(found.as_posix()).relative_to(
            PurePosixPath(before.parent.as_posix())
        )
    except ValueError:
        return found
    moved = here / Path(*inside.parts)
    return moved if moved.exists() else found


def _field(value: JsonValue, *keys: str) -> JsonValue:
    """``value[keys[0]][keys[1]]...``, None where a key is missing or a value is no object."""
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _name(entry: dict[str, JsonValue]) -> str:
    return str(entry.get("imageName") or entry.get("entryID") or "")


def _image(entry: dict[str, JsonValue], previous: str, here: Path) -> QuPathImage | str:
    """One entry of ``project.qpproj`` as an image, or why it is left out."""
    builder = entry.get("serverBuilder")
    if not isinstance(builder, dict) or builder.get("builderType") != "uri":
        return "transformed in QuPath"
    file = uri_path(str(builder.get("uri") or ""))
    if file is None:
        return "not a file on this computer"
    file = _moved(file, previous, here)
    if not file.exists():
        return f"{file} is missing"
    given = builder.get("args")
    args = [str(arg) for arg in given] if isinstance(given, list) else []
    flags = [index for index, arg in enumerate(args[:-1]) if arg in ("--series", "-s")]
    series = args[flags[0] + 1] if flags else ""
    width = _field(builder, "metadata", "pixelCalibration", "pixelWidth")
    size = _field(width, "value") if _field(width, "unit") == MICROMETRE else None
    number = entry.get("entryID")
    return QuPathImage(
        entry_id=number if isinstance(number, int) else 0,
        name=_name(entry),
        path=str(file),
        series=int(series) if series.isdigit() else None,
        pixel_size_um=float(size) if isinstance(size, int | float) and size > 0 else None,
    )


def read_qupath_project(path: str | os.PathLike[str]) -> QuPathProject:
    """The images of the QuPath project *path* (its folder or ``project.qpproj``), in its order.
    An image that is not a local file, was transformed in QuPath or whose file is missing is
    left out with its reason; ``ValueError`` when *path* holds no readable QuPath project."""
    found = qupath_project_file(path)
    if found is None:
        raise ValueError(f"{path} is not a QuPath project (no {QUPATH_PROJECT_FILE})")
    try:
        held = JSON_OBJECT.validate_json(found.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ValueError(f"{found} cannot be read as a QuPath project: {exc}") from exc
    entries = held.get("images", [])
    if not isinstance(entries, list):
        raise ValueError(f"{found} is not a QuPath project")
    images: list[QuPathImage] = []
    skipped: list[dict[str, str]] = []
    for entry in entries:
        if isinstance(entry, dict):
            image = _image(entry, str(held.get("uri") or ""), found.parent)
            if isinstance(image, QuPathImage):
                images.append(image)
            else:
                skipped.append({"name": _name(entry), "reason": image})
    return QuPathProject(found, images, skipped)
