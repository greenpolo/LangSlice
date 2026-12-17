"""Section images made from slides and QuPath projects, and where they live.

Images are converted when they are added: each section of a slide (a CZI, ND2, LIF, VSI, SVS,
NDPI, multi-image OME-TIFF or OME-Zarr; :mod:`langslice.core.sections.slides`) and each image of
a QuPath project becomes one pyramidal OME-TIFF, and the job lists those files as any other
section images. The originals are never changed. A project keeps its converted images in
``<project>/converted/``, a job made from an image folder in ``<job folder>/converted/``; each
source folder (or QuPath project) gets one folder there, whose ``langslice-converted.json``
records where each file came from, so adding the same slide again reuses its files.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock
from pydantic import Field, ValidationError

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.sections.discovery import IMAGE_EXTENSIONS, natural_key
from langslice.core.sections.slides import (
    CONVERTED_SUFFIX,
    Scene,
    SlideReader,
    is_slide,
    open_slide,
    section_scenes,
    slide_format,
    slide_stem,
    write_scene,
)
from langslice.job.folder.layout import locate_job_folder
from langslice.job.imports.qupath import qupath_project_file, read_qupath_project
from langslice.job.settings.spec import Strict
from langslice.runtime.files import write_json_atomic

CONVERTED_DIR = "converted"
RECORD_FILE = "langslice-converted.json"
RECORD_FORMAT = 1
_UNSAFE = re.compile(r"[^A-Za-z0-9_.\-]+")


class ConvertedFile(Strict):
    """Where one converted section image came from: the source file as it was (size and
    modification time), the scene in it, the pixel size written, and the QuPath project and
    image it was listed as, when it came from one."""

    source: str
    scene: int
    scene_name: str
    source_size: int
    source_mtime_ns: int
    pixel_size_um: float | None = None
    qupath_project: str = ""
    qupath_entry: int | None = None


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
class SectionImages:
    """What a set of added paths gives: the section image files in order, and each source
    left out with its reason (``{"name", "reason"}``)."""

    images: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class _Wanted:
    """One source to convert: all of a slide's sections (*scene* None) or one scene."""

    source: str
    group: Path
    scene: int | None = None
    all_scenes: bool = True
    pixel_size_um: float | None = None
    qupath_project: str = ""
    qupath_entry: int | None = None


def converted_folder(into: Path, group: Path) -> Path:
    """The folder under *into* for the sections of the files of *group* (a source folder or a
    QuPath project's folder): its name, then a short digest of its full path."""
    digest = hashlib.sha1(os.path.normcase(str(group.resolve())).encode()).hexdigest()[:8]
    name = _UNSAFE.sub("_", group.name).strip("._") or "images"
    return into / f"{name}-{digest}"


def _stamp(path: str) -> tuple[int, int]:
    """Size and modification time of a file, or of a folder's files (an OME-Zarr)."""
    where = Path(path)
    if where.is_dir():
        size, newest = 0, 0
        for item in where.rglob("*"):
            if item.is_file():
                info = item.stat()
                size, newest = size + info.st_size, max(newest, info.st_mtime_ns)
        return size, newest
    info = where.stat()
    return info.st_size, info.st_mtime_ns


def read_record(folder: Path) -> ConvertedRecord:
    """The record of converted folder *folder* (empty when it has none or it cannot be read)."""
    try:
        return ConvertedRecord.model_validate_json(
            (folder / RECORD_FILE).read_text(encoding="utf-8")
        )
    except (OSError, ValidationError):
        return ConvertedRecord()


def converted_from(path: str | os.PathLike[str]) -> ConvertedFile | None:
    """Where the section image *path* came from, None for an image that was not converted."""
    where = Path(path)
    return read_record(where.parent).files.get(where.name)


def is_input(path: str | os.PathLike[str]) -> bool:
    """Whether *path* is something images are added from: a section image, a slide, or a
    QuPath project (its folder or ``project.qpproj``)."""
    where = Path(path)
    if qupath_project_file(where) is not None:
        return True
    if slide_format(where) is not None:
        return True
    return where.is_file() and where.suffix.lower() in IMAGE_EXTENSIONS


def _scene_file(source: str, scene: int) -> str:
    return f"{_UNSAFE.sub('_', slide_stem(source))}_s{scene + 1:02d}{CONVERTED_SUFFIX}"


def _wanted(paths: list[str], skipped: list[dict[str, str]]) -> list[str | _Wanted]:
    """Each section image as it is (a path) or to convert, in the order given."""
    out: list[str | _Wanted] = []
    for given in paths:
        path = Path(os.path.abspath(os.path.expanduser(given)))
        project = qupath_project_file(path)
        if project is not None:
            try:
                read = read_qupath_project(project)
            except ValueError as exc:
                skipped.append({"name": str(path), "reason": str(exc)})
                continue
            skipped += read.skipped
            out += [
                _Wanted(
                    source=image.path,
                    group=project.parent,
                    scene=image.series,
                    all_scenes=False,
                    pixel_size_um=image.pixel_size_um,
                    qupath_project=str(project),
                    qupath_entry=image.entry_id,
                )
                for image in read.images
            ]
        elif slide_format(path) is not None and (path.is_dir() or is_slide(path)):
            out.append(_Wanted(source=str(path), group=path.parent))
        elif path.is_dir():
            entries = sorted(os.listdir(path), key=natural_key)
            inside = [str(path / name) for name in entries if is_input(path / name)]
            out += _wanted([item for item in inside if qupath_project_file(item) is None], skipped)
        elif path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            out.append(str(path))
    return out


def has_slides(paths: list[str]) -> bool:
    """Whether *paths* (files or folders) name anything to convert."""
    return any(not isinstance(item, str) for item in _wanted(paths, []))


class _Converter:
    """Converts sources into one converted folder, its record kept current after each file."""

    def __init__(self, folder: Path, progress: Progress | None) -> None:
        self.folder = folder
        self.progress = progress
        self.record = read_record(folder)

    def save(self) -> None:
        write_json_atomic(self.folder / RECORD_FILE, self.record.model_dump(mode="json"))

    def current(self, name: str, wanted: _Wanted, stamp: tuple[int, int]) -> bool:
        held = self.record.files.get(name)
        return (
            held is not None
            and (self.folder / name).is_file()
            and (held.source_size, held.source_mtime_ns) == stamp
            and held.pixel_size_um == wanted.pixel_size_um
            and held.qupath_entry == wanted.qupath_entry
        )

    def write(
        self, reader: SlideReader, scene: Scene, wanted: _Wanted, stamp: tuple[int, int]
    ) -> str:
        name = _scene_file(wanted.source, scene.index)
        if not self.current(name, wanted, stamp):

            def heard(fraction: float) -> None:
                if self.progress is not None:
                    self.progress(Converting(wanted.source, scene.name, fraction))

            write_scene(
                reader,
                scene,
                self.folder / name,
                pixel_size_um=wanted.pixel_size_um,
                progress=heard,
            )
            files = dict(self.record.files)
            files[name] = ConvertedFile(
                source=wanted.source,
                scene=scene.index,
                scene_name=scene.name,
                source_size=stamp[0],
                source_mtime_ns=stamp[1],
                pixel_size_um=wanted.pixel_size_um,
                qupath_project=wanted.qupath_project,
                qupath_entry=wanted.qupath_entry,
            )
            self.record = self.record.model_copy(update={"files": files})
            self.save()
        return str(self.folder / name)

    def convert(self, wanted: _Wanted) -> list[str]:
        stamp = _stamp(wanted.source)
        if wanted.all_scenes:
            held = self.record.sources.get(wanted.source)
            if (
                held is not None
                and (held.source_size, held.source_mtime_ns) == stamp
                and all(self.current(name, wanted, stamp) for name in held.files)
            ):
                return [str(self.folder / name) for name in held.files]
        elif wanted.scene is not None:
            name = _scene_file(wanted.source, wanted.scene)
            if self.current(name, wanted, stamp):
                return [str(self.folder / name)]
        reader = open_slide(wanted.source)
        try:
            scenes = section_scenes(reader.scenes)
            if not wanted.all_scenes:
                chosen = (
                    scenes[:1]
                    if wanted.scene is None
                    else [scene for scene in reader.scenes if scene.index == wanted.scene]
                )
                if not chosen:
                    raise ValueError(f"{wanted.source} has no series {wanted.scene}")
                scenes = chosen
            written = [self.write(reader, scene, wanted, stamp) for scene in scenes]
        finally:
            reader.close()
        if wanted.all_scenes:
            sources = dict(self.record.sources)
            sources[wanted.source] = SourceFiles(
                source_size=stamp[0],
                source_mtime_ns=stamp[1],
                files=[Path(path).name for path in written],
            )
            self.record = self.record.model_copy(update={"sources": sources})
            self.save()
        return written


def section_images(
    paths: list[str],
    into: str | os.PathLike[str],
    *,
    progress: Progress | None = None,
) -> SectionImages:
    """The section image files *paths* give, converting what LangSlice does not read as it is.

    Each path is a section image (kept where it is), a slide (each section converted), a
    QuPath project (each image converted at the pixel size set in QuPath) or a folder of
    those (its QuPath projects are not opened from a folder of images). Converted files go
    under *into* (:func:`converted_folder`) and are reused while their source is unchanged.
    A source that cannot be read is left out with its reason.
    """
    skipped: list[dict[str, str]] = []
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
            skipped.append({"name": item.source, "reason": str(exc) or type(exc).__name__})
    return SectionImages(list(dict.fromkeys(images)), skipped)


def folder_images(
    image_folder: str | os.PathLike[str],
    job_dir: str | os.PathLike[str] | None = None,
    *,
    progress: Progress | None = None,
) -> dict[str, str]:
    """Each section image of a job made from *image_folder*, by name, when the folder holds
    slides (each slide's sections converted into ``<job folder>/converted``); empty when it
    holds none, so the job reads the folder's images itself.

    ``ValueError`` when no slide of the folder could be read.
    """
    if not has_slides([os.fspath(image_folder)]):
        return {}
    job_folder = locate_job_folder(image_folder, job_dir, register=False)
    found = section_images([os.fspath(image_folder)], job_folder / CONVERTED_DIR, progress=progress)
    if not found.images:
        raise ValueError(
            f"No section could be read from {image_folder}: {describe_skipped(found.skipped)}"
        )
    return {Path(path).name: path for path in found.images}


def describe_skipped(skipped: list[dict[str, str]]) -> str:
    """The sources left out, one sentence each, for a message."""
    return " ".join(f"{item['name']}: {item['reason']}." for item in skipped)
