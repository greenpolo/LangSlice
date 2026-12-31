"""Section images made from slides and QuPath projects, and where they live.

Each section of a slide and each image of a QuPath project becomes one pyramidal OME-TIFF when it
is added, under the project's (or job folder's) ``converted/``: one folder per source folder or
QuPath project, whose ``langslice-converted.json`` records where each file came from, so a slide
added again reuses them. Where the slide's reader reads windows fast the file is a working copy
(``working/<name>``, full resolution read from the slide), else a full copy (``<name>``).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from filelock import FileLock
from pydantic import Field, ValidationError

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.refusal import RefusedError
from langslice.core.sections.discovery import IMAGE_EXTENSIONS, natural_key
from langslice.core.sections.slides import (
    CONVERTED_SUFFIX,
    OriginalScene,
    Scene,
    SlideReader,
    is_slide,
    level_sizes,
    open_slide,
    section_scenes,
    slide_format,
    slide_stem,
    working_level,
    write_scene,
)
from langslice.job.folder.layout import locate_job_folder
from langslice.job.imports.qupath import qupath_project_file, read_qupath_project
from langslice.job.settings.spec import Strict
from langslice.runtime.files import write_json_atomic

CONVERTED_DIR = "converted"
WORKING_DIR = "working"
RECORD_FILE = "langslice-converted.json"
RECORD_FORMAT = 2
_UNSAFE = re.compile(r"[^A-Za-z0-9_.\-]+")


class ConvertedFile(Strict):
    """Where one converted file came from: the source as it was, its scene, the pixel size
    written and the QuPath entry it was listed as; *resolution* ``working`` for a working copy
    of a scene of ``size_px`` full-resolution pixels at ``scene_pixel_size_um``."""

    source: str
    scene: int
    scene_name: str
    source_size: int
    source_mtime_ns: int
    pixel_size_um: float | None = None
    qupath_project: str = ""
    qupath_entry: int | None = None
    resolution: Literal["full", "working"] = "full"
    size_px: tuple[int, int] | None = None
    scene_pixel_size_um: float | None = None


class SourceFiles(Strict):
    """Every section of one slide, converted from the slide as it was."""

    source_size: int
    source_mtime_ns: int
    files: list[str] = Field(default_factory=list)


class ConvertedRecord(Strict):
    """A converted folder's ``langslice-converted.json``."""

    format: int = RECORD_FORMAT
    files: dict[str, ConvertedFile] = Field(default_factory=dict)
    sources: dict[str, SourceFiles] = Field(default_factory=dict)


@dataclass(frozen=True)
class Converting:
    """Progress of one conversion: the source file, which scene, and the fraction of it done."""

    source: str
    scene: str
    fraction: float


Progress = Callable[[Converting], None]


@dataclass(frozen=True)
class Skipped:
    """A source left out of the section images, with the reason."""

    name: str
    reason: str


@dataclass(frozen=True)
class SectionImages:
    """The section image files a set of added paths gives, in order, and each source left out."""

    images: list[str] = field(default_factory=list[str])
    skipped: list[Skipped] = field(default_factory=list[Skipped])


@dataclass(frozen=True)
class WholeSlide:
    """A slide to convert whole: each of its sections (:func:`section_scenes`)."""

    source: str
    group: Path


@dataclass(frozen=True)
class QuPathImage:
    """Series *series* of *source* (None: its first section), at the project's pixel size,
    listed as entry *entry* of the QuPath project *project*."""

    source: str
    group: Path
    series: int | None
    pixel_size_um: float | None
    project: str
    entry: int | None


Wanted = WholeSlide | QuPathImage


def converted_folder(into: Path, group: Path) -> Path:
    """The folder under *into* for the files of *group* (a source folder or a QuPath project's
    folder): its name, then a short digest of its full path."""
    digest = hashlib.sha1(os.path.normcase(str(group.resolve())).encode()).hexdigest()[:8]
    name = _UNSAFE.sub("_", group.name).strip("._") or "images"
    return into / f"{name}-{digest}"


def _stamp(path: str) -> tuple[int, int]:
    """Size and modification time of a file, or of a folder's files (an OME-Zarr)."""
    where = Path(path)
    if not where.is_dir():
        info = where.stat()
        return info.st_size, info.st_mtime_ns
    found = [item.stat() for item in where.rglob("*") if item.is_file()]
    return sum(info.st_size for info in found), max((info.st_mtime_ns for info in found), default=0)


def read_record(folder: Path) -> ConvertedRecord:
    """The record of converted folder *folder* (empty when it has none or it cannot be read)."""
    try:
        text = (folder / RECORD_FILE).read_text(encoding="utf-8")
        return ConvertedRecord.model_validate_json(text)
    except (OSError, ValidationError):
        return ConvertedRecord()


def _record_folder(path: Path) -> Path:
    return path.parent.parent if path.parent.name == WORKING_DIR else path.parent


def converted_from(path: str | os.PathLike[str]) -> ConvertedFile | None:
    """Where the section image *path* came from, None for an image that was not converted."""
    where = Path(path)
    return read_record(_record_folder(where)).files.get(where.name)


def original_scene(path: str | os.PathLike[str]) -> OriginalScene | None:
    """The slide scene whose full-resolution pixels the working copy *path* stands for."""
    held = converted_from(path)
    if held is None or held.resolution != "working" or held.size_px is None:
        return None
    return OriginalScene(held.source, held.scene, held.size_px, held.scene_pixel_size_um)


def full_copy(path: str | os.PathLike[str]) -> Path:
    """The section image *path* at full resolution, for a program that opens the file: itself,
    or a working copy's full copy (``<name>`` beside ``working/``), written from the slide the
    first time. Refused when the slide is gone or changed."""
    where = Path(path)
    held = converted_from(where)
    if held is None or held.resolution == "full":
        return where
    folder = _record_folder(where)
    out = folder / where.name
    with FileLock(str(folder / ".lock"), timeout=-1):
        if out.is_file():
            return out
        try:
            stamp = _stamp(held.source)
        except OSError as exc:
            raise RefusedError(
                f"The slide {held.source} that {where.name} was added from is not there any "
                "more; a full-resolution copy is written from it. Put it back or add it again.",
                path=held.source,
            ) from exc
        if stamp != (held.source_size, held.source_mtime_ns):
            raise RefusedError(
                f"The slide {held.source} changed since {where.name} was added from it; add "
                "it again.",
                path=held.source,
            )
        with _opened(held.source) as reader:
            (scene,) = [scene for scene in reader.scenes if scene.index == held.scene]
            write_scene(reader, scene, out, pixel_size_um=held.pixel_size_um)
    return out


def is_input(path: str | os.PathLike[str]) -> bool:
    """Whether images are added from *path*: a section image, a slide or a QuPath project."""
    where = Path(path)
    if qupath_project_file(where) is not None or slide_format(where) is not None:
        return True
    return where.is_file() and where.suffix.lower() in IMAGE_EXTENSIONS


def _scene_file(source: str, scene: int) -> str:
    return f"{_UNSAFE.sub('_', slide_stem(source))}_s{scene + 1:02d}{CONVERTED_SUFFIX}"


def _converts(path: Path) -> bool:
    return slide_format(path) is not None and (path.is_dir() or is_slide(path))


def _wanted(paths: list[str], skipped: list[Skipped]) -> list[str | Wanted]:
    """Each section image as it is (a path) or to convert, in the order given."""
    out: list[str | Wanted] = []
    for given in paths:
        path = Path(os.path.abspath(os.path.expanduser(given)))
        project = qupath_project_file(path)
        if project is not None:
            try:
                read = read_qupath_project(project)
            except ValueError as exc:
                skipped.append(Skipped(str(path), str(exc)))
                continue
            skipped += [Skipped(item["name"], item["reason"]) for item in read.skipped]
            out += [
                QuPathImage(
                    image.path,
                    project.parent,
                    image.series,
                    image.pixel_size_um,
                    str(project),
                    image.entry_id,
                )
                for image in read.images
            ]
        elif _converts(path):
            out.append(WholeSlide(str(path), path.parent))
        elif path.is_dir():
            entries = sorted(os.listdir(path), key=natural_key)
            inside = [str(path / name) for name in entries if is_input(path / name)]
            out += _wanted([item for item in inside if qupath_project_file(item) is None], skipped)
        elif path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            out.append(str(path))
    return out


def has_slides(paths: list[str]) -> bool:
    """Whether *paths* (files or folders) name a slide or a QuPath project to convert, from
    their names and headers alone."""
    for given in paths:
        path = Path(os.path.abspath(os.path.expanduser(given)))
        if qupath_project_file(path) is not None or _converts(path):
            return True
        if path.is_dir() and any(_converts(entry) for entry in path.iterdir()):
            return True
    return False


class _Converter:
    """Converts sources into one converted folder, its record kept current after each file."""

    def __init__(self, folder: Path, progress: Progress | None) -> None:
        self.folder = folder
        self.progress = progress
        self.record = read_record(folder)

    def _keep(self, record: ConvertedRecord) -> None:
        self.record = record
        write_json_atomic(self.folder / RECORD_FILE, record.model_dump(mode="json"))

    def listed(self, name: str) -> Path:
        """The file a section image of the record is: its working or full copy."""
        held = self.record.files.get(name)
        working = held is not None and held.resolution == "working"
        return self.folder / WORKING_DIR / name if working else self.folder / name

    def current(self, name: str, wanted: Wanted, stamp: tuple[int, int]) -> bool:
        held = self.record.files.get(name)
        qupath = wanted if isinstance(wanted, QuPathImage) else None
        return (
            held is not None
            and self.listed(name).is_file()
            and (held.source_size, held.source_mtime_ns) == stamp
            and held.pixel_size_um == (None if qupath is None else qupath.pixel_size_um)
            and held.qupath_entry == (None if qupath is None else qupath.entry)
        )

    def write(
        self, reader: SlideReader, scene: Scene, wanted: Wanted, stamp: tuple[int, int]
    ) -> str:
        name = _scene_file(wanted.source, scene.index)
        if self.current(name, wanted, stamp):
            return str(self.listed(name))

        def heard(fraction: float) -> None:
            if self.progress is not None:
                self.progress(Converting(wanted.source, scene.name, fraction))

        qupath = wanted if isinstance(wanted, QuPathImage) else None
        size_um = None if qupath is None else qupath.pixel_size_um
        found = slide_format(wanted.source)
        level = working_level(level_sizes(scene.size)) if found is None or found.windows else 0
        out = self.folder / WORKING_DIR / name if level else self.folder / name
        for stale in (self.folder / name, self.folder / WORKING_DIR / name):
            stale.unlink(missing_ok=True)
        write_scene(reader, scene, out, first_level=level, pixel_size_um=size_um, progress=heard)
        made = ConvertedFile(
            source=wanted.source,
            scene=scene.index,
            scene_name=scene.name,
            source_size=stamp[0],
            source_mtime_ns=stamp[1],
            pixel_size_um=size_um,
            qupath_project="" if qupath is None else qupath.project,
            qupath_entry=None if qupath is None else qupath.entry,
            resolution="working" if level else "full",
            size_px=scene.size,
            scene_pixel_size_um=size_um if size_um is not None else scene.pixel_size_um,
        )
        self._keep(self.record.model_copy(update={"files": {**self.record.files, name: made}}))
        return str(out)

    def convert(self, wanted: Wanted) -> list[str]:
        stamp = _stamp(wanted.source)
        known: list[str] | None = None
        match wanted:
            case QuPathImage(series=int() as series):
                known = [_scene_file(wanted.source, series)]
            case WholeSlide(source=source) if held := self.record.sources.get(source):
                known = held.files if (held.source_size, held.source_mtime_ns) == stamp else None
            case _:
                pass
        if known is not None and all(self.current(name, wanted, stamp) for name in known):
            return [str(self.listed(name)) for name in known]
        with _opened(wanted.source) as reader:
            scenes = section_scenes(reader.scenes)
            if isinstance(wanted, QuPathImage) and wanted.series is not None:
                scenes = [scene for scene in reader.scenes if scene.index == wanted.series]
                if not scenes:
                    raise ValueError(f"{wanted.source} has no series {wanted.series}")
            if isinstance(wanted, QuPathImage):
                scenes = scenes[:1]
            written = [self.write(reader, scene, wanted, stamp) for scene in scenes]
        if isinstance(wanted, WholeSlide):
            files = [Path(path).name for path in written]
            made = SourceFiles(source_size=stamp[0], source_mtime_ns=stamp[1], files=files)
            sources = {**self.record.sources, wanted.source: made}
            self._keep(self.record.model_copy(update={"sources": sources}))
        return written


@contextlib.contextmanager
def _opened(source: str) -> Iterator[SlideReader]:
    reader = open_slide(source)
    try:
        yield reader
    finally:
        reader.close()


def section_images(
    paths: list[str],
    into: str | os.PathLike[str],
    *,
    progress: Progress | None = None,
) -> SectionImages:
    """The section image files *paths* give: a section image kept where it is, each section of
    a slide and each image of a QuPath project (at its pixel size) converted under *into*, a
    folder of those (its QuPath projects not opened). A source that cannot be read is skipped."""
    skipped: list[Skipped] = []
    images: list[str] = []
    for item in _wanted(paths, skipped):
        if isinstance(item, str):
            images.append(item)
            continue
        folder = converted_folder(Path(into), item.group)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(folder / ".lock"), timeout=-1):
                images += _Converter(folder, progress).convert(item)
        except IMAGE_FAILURES as exc:
            skipped.append(Skipped(item.source, str(exc) or type(exc).__name__))
    return SectionImages(list(dict.fromkeys(images)), skipped)


def folder_images(
    image_folder: str | os.PathLike[str],
    job_dir: str | os.PathLike[str] | None = None,
    *,
    progress: Progress | None = None,
) -> dict[str, str]:
    """Each section image by name of a job made from *image_folder* when it holds slides
    (converted into ``<job folder>/converted``), else empty; ``ValueError`` when none reads."""
    if not has_slides([os.fspath(image_folder)]):
        return {}
    job_folder = locate_job_folder(image_folder, job_dir)
    found = section_images([os.fspath(image_folder)], job_folder / CONVERTED_DIR, progress=progress)
    if not found.images:
        raise ValueError(
            f"No section could be read from {image_folder}: {describe_skipped(found.skipped)}"
        )
    return {Path(path).name: path for path in found.images}


def describe_skipped(skipped: list[Skipped]) -> str:
    """The sources left out, one sentence each, for a message."""
    return " ".join(f"{item.name}: {item.reason}." for item in skipped)
