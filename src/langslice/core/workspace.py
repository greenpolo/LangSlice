"""The core workspace: one job's sections and atlas, and their caches."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from PIL import Image

from langslice.core.atlas.load import get_position_range_mm, load_atlas
from langslice.core.pictures.frame import Rendered
from langslice.core.sections.reading import (
    channel_planes,
    read_pixel_size_um,
    read_working_image,
    read_working_pages,
    working_size,
)
from langslice.core.space import Plane, atlas_space_context, slice_axis_ends
from langslice.runtime.files import atomic_file
from langslice.runtime.machine import memory_share_bytes

if TYPE_CHECKING:
    from langslice.core.sections.cells import CellChannel

logger = logging.getLogger(__name__)

_Read = TypeVar("_Read")


@dataclass(frozen=True)
class ImageSettings:
    """The settings of a job the core reads, and only those."""

    atlas: str
    plane: Plane
    preprocess: str
    supplied_pixel_size: object
    stack_pixel_size_um: float | None
    file_pixel_sizes_um: Mapping[str, float]
    channel_names: tuple[str, ...] | None
    picture_level: str
    missing_transform: str
    cell_channels: tuple[CellChannel, ...] = ()


@dataclass(frozen=True)
class KeptFiles:
    """What a job keeps of its sections' images as files, under *folder* of the job folder.

    Names hold what each file keeps and its image's size and time; *version* changes every name.
    """

    folder: str = "cache/renders"
    version: int = 1


KEPT_FILES = KeptFiles()


@dataclass(frozen=True)
class KeptImages:
    """How much of its sections' images a workspace keeps in memory once it has read them.

    The working copies read last (each is read to make its section's opening image) and the
    channel planes read last (by a section's first picture, a zoom or a fit on its raw
    channels), each within *memory_share* of this process's share of the machine's memory;
    the one read last is always kept. A working copy holds four bytes a pixel, 28 MB at the
    largest working size, and a colour file's planes 21 MB, so a brain of a hundred such
    sections is 2.8 GB of copies and 2.1 GB of planes. A section dropped is read from its
    file again when asked for.
    """

    memory_share: float = 0.0625


KEPT_IMAGES = KeptImages()


def working_copy_bytes(held: tuple[Image.Image, float]) -> int:
    """The memory a working copy holds: PIL keeps a colour pixel in four bytes."""
    image = held[0]
    return image.width * image.height * (1 if image.mode in ("1", "L", "P") else 4)


def channel_planes_bytes(held: tuple[tuple[str, ...], list[Any]]) -> int:
    """The memory a section's channel planes hold."""
    return sum(int(plane.nbytes) for plane in held[1])


@dataclass
class Workspace:
    """One job's sections and atlas: what a core operation needs that is not stack state."""

    settings: ImageSettings
    image_folder: str
    images: dict[str, str] = field(default_factory=dict)
    emit: Callable[[str], None] | None = None
    atlas_loader: Callable[[str], Any] = load_atlas
    render_cache: dict[tuple[str, bool, int, int, str], Image.Image] = field(
        default_factory=dict, repr=False
    )
    render_scale: dict[tuple[str, bool, int, int, str], float] = field(
        default_factory=dict, repr=False
    )
    source_cache: OrderedDict[str, tuple[Image.Image, float]] = field(
        default_factory=OrderedDict, repr=False
    )
    channel_cache: OrderedDict[str, tuple[tuple[str, ...], list[Any]]] = field(
        default_factory=OrderedDict, repr=False
    )
    intensity_cache: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    frame_cache: OrderedDict[tuple[Any, ...], Any] = field(default_factory=OrderedDict, repr=False)
    plane_cache: OrderedDict[tuple[float, str, float, float, bool], Rendered] = field(
        default_factory=OrderedDict, repr=False
    )
    image_cache: OrderedDict[tuple[str, str], Any] = field(default_factory=OrderedDict, repr=False)
    cell_cache: dict[tuple[str, int, int], Any] = field(default_factory=dict, repr=False)
    job_folder: str | None = None
    _atlas: Any = field(default=None, repr=False)
    _range: tuple[float, float] | None = field(default=None, repr=False)
    _pixel_sizes: dict[str, float | None] = field(default_factory=dict, repr=False)
    _kept_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _working_sizes: dict[str, tuple[tuple[int, int], float]] = field(
        default_factory=dict, repr=False
    )

    def _kept(
        self,
        cache: OrderedDict[str, _Read],
        slice_id: str,
        read: Callable[[], _Read],
        size: Callable[[_Read], int],
    ) -> _Read:
        """*slice_id*'s entry of *cache*, read when it holds none; then the entries read
        longest ago are dropped while the cache holds more than :class:`KeptImages` allows."""
        with self._kept_lock:
            held = cache.get(slice_id)
            if held is not None:
                cache.move_to_end(slice_id)
                return held
        held = read()
        with self._kept_lock:
            cache[slice_id] = held
            cache.move_to_end(slice_id)
            room = memory_share_bytes(KEPT_IMAGES.memory_share)
            while len(cache) > 1 and sum(size(entry) for entry in cache.values()) > room:
                cache.popitem(last=False)
        return held

    def progress(self, message: str) -> None:
        """Say *message*: through ``emit`` when the host gave one, and always in the log."""
        if self.emit is not None:
            self.emit(message)
        logger.info(message)

    def image_path(self, slice_id: str) -> str:
        """The file of a section image: the job's listed one, else its name in the image folder."""
        return self.images.get(slice_id) or os.path.join(self.image_folder, slice_id)

    def working_source(self, slice_id: str) -> tuple[Image.Image, float]:
        """``(working copy, file pixels per working pixel)`` of one section.

        Shared: read it, never mutate it in place.
        """

        def read() -> tuple[Image.Image, float]:
            image, factor = read_working_image(self.image_path(slice_id))
            self._working_sizes[slice_id] = (image.size, factor)
            return image, factor

        return self._kept(self.source_cache, slice_id, read, working_copy_bytes)

    def working_size(self, slice_id: str) -> tuple[tuple[int, int], float]:
        """``((width, height), file pixels per working pixel)`` of one section's working copy.

        Read from the file's header, which decodes nothing; a file whose header does not say
        is read as :meth:`working_source` reads it.
        """
        held = self._working_sizes.get(slice_id)
        if held is None:
            held = working_size(self.image_path(slice_id))
            if held is None:
                image, factor = self.working_source(slice_id)
                held = (image.size, factor)
            self._working_sizes[slice_id] = held
        return held

    def kept_file(self, slice_id: str, what: object, suffix: str) -> Path | None:
        """The file keeping *what* (JSON-able) of *slice_id*; None without a job folder or image."""
        if self.job_folder is None:
            return None
        try:
            held = os.stat(self.image_path(slice_id))
        except OSError:
            return None
        settings = self.settings
        named = json.dumps(
            [
                KEPT_FILES.version,
                slice_id,
                what,
                held.st_size,
                held.st_mtime_ns,
                settings.preprocess,
                repr(settings.channel_names),
            ],
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(named.encode("utf-8")).hexdigest()[:32]
        return Path(self.job_folder) / KEPT_FILES.folder / f"{digest}{suffix}"

    def channel_names(self, slice_id: str) -> tuple[str, ...]:
        """One section's raw channel names, from the kept file when an earlier process read them."""
        cached = self.channel_cache.get(slice_id)
        if cached is not None:
            return cached[0]
        path = self.kept_file(slice_id, "channel names", ".json")
        if path is not None and path.exists():
            try:
                names = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                names = None
            if isinstance(names, list) and all(isinstance(name, str) for name in names):
                return tuple(names)
        names = tuple(str(name) for name in self.section_channels(slice_id)[0])
        if path is not None:
            with contextlib.suppress(OSError), atomic_file(path) as handle:
                handle.write(json.dumps(list(names)).encode("utf-8"))
        return names

    def section_channels(self, slice_id: str) -> tuple[tuple[str, ...], list[Any]]:
        """``(names, raw 8-bit planes)`` of one section at working size.

        A single colour file is red/green/blue (``gray`` when the three are
        equal); a multi-page file is one plane per page, named by the host's
        ``inputs["channel_names"]`` when it gave one per page, else ch1, ch2...
        """

        def read() -> tuple[tuple[str, ...], list[Any]]:
            pages, _factor = read_working_pages(self.image_path(slice_id))
            names = self.settings.channel_names
            return channel_planes(pages, None if names is None else list(names))

        return self._kept(self.channel_cache, slice_id, read, channel_planes_bytes)

    @property
    def atlas(self) -> Any:
        if self._atlas is None:
            self._atlas = self.atlas_loader(self.settings.atlas)
        return self._atlas

    @property
    def brain_scale(self) -> float:
        """The atlas brain's size next to the adult mouse's, which distances are multiplied by."""
        from langslice.core.atlas.brain_size import brain_scale

        return brain_scale(self.atlas)

    @property
    def position_range(self) -> tuple[float, float]:
        if self._range is None:
            self._range = get_position_range_mm(self.atlas, plane=self.settings.plane)
        return self._range

    @property
    def axis_ends(self) -> tuple[str, str]:
        """(low, high) anatomical ends of this run's slicing axis."""
        return slice_axis_ends(atlas_space_context(self.atlas), self.settings.plane)

    def calibration(self, slice_id: str) -> tuple[float | None, str]:
        """``(micrometres per pixel of the FILE, source)`` for one section.

        The host's pixel size wins when given, per file over the whole stack;
        otherwise the file's own tags answer. ``(None, "")`` when nothing says.
        """
        host = self.settings.file_pixel_sizes_um.get(slice_id, self.settings.stack_pixel_size_um)
        if host is not None:
            return host, "host"
        if slice_id not in self._pixel_sizes:
            self._pixel_sizes[slice_id] = read_pixel_size_um(self.image_path(slice_id))
        from_file = self._pixel_sizes[slice_id]
        return (from_file, "file") if from_file else (None, "")

    @property
    def species(self) -> str:
        metadata = getattr(self.atlas, "metadata", None)
        return str((metadata or {}).get("species", "mouse"))
