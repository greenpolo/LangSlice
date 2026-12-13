"""The core workspace: one job's sections and atlas, and their caches.

:class:`Workspace` is everything the core operations (renders, atlas sections,
fits, deformations, the image-correction handoff) need that is not stack state:
the few settings the core reads (:class:`ImageSettings`), the image folder,
the atlas, each section's working copy, raw channels and pixel size, and the
render caches. It knows nothing of the agent: no model, no message images,
and nothing of the job's form beyond its :class:`ImageSettings`. The agent
driver wraps it (:class:`langslice.agent.engine.EngineContext` adds the
model and the cache of encoded message images), and every core module takes
a ``Workspace``, so a script can build one and call them without the agent
framework loaded.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from langslice.core.atlas.load import get_position_range_mm, load_atlas
from langslice.core.geometry.pixel_frames import Rendered
from langslice.core.sections.reading import (
    channel_planes,
    host_preprocess,
    normalize_image,
    read_pixel_size_um,
    read_working_image,
    read_working_pages,
)
from langslice.core.space import Plane, atlas_space_context, slice_axis_ends

if TYPE_CHECKING:
    from langslice.core.sections.cells import CellChannel

logger = logging.getLogger(__name__)

HostPreprocessing = Mapping[str, str | bool | float | Sequence[float]]


@dataclass(frozen=True)
class ImageSettings:
    """The settings of a job the core reads, and only those.

    The job makes one from its form and hands it to the workspace; the core
    knows nothing else of the job's settings (its tasks, what is frozen or
    disabled).
    """

    atlas: str
    plane: Plane
    preprocess: str
    host_preprocessing: HostPreprocessing | None
    supplied_pixel_size: object
    stack_pixel_size_um: float | None
    file_pixel_sizes_um: Mapping[str, float]
    channel_names: tuple[str, ...] | None
    picture_level: str
    settings_text: str
    missing_transform: str
    cell_channels: tuple[CellChannel, ...] = ()


@dataclass(frozen=True)
class KeptFiles:
    """What a job keeps of its sections' images as files, so a process that
    starts later reads them instead of decoding every image again: under
    *folder* of the job folder, each named by what it holds and its image
    file's size and time; *version* changes every name when what they hold
    changes."""

    folder: str = "cache/renders"
    version: int = 1


KEPT_FILES = KeptFiles()


@dataclass
class Workspace:
    """One job's sections and atlas: everything a core operation needs that
    is not stack state."""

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
    source_cache: dict[str, tuple[Image.Image, float]] = field(default_factory=dict, repr=False)
    channel_cache: dict[str, tuple[tuple[str, ...], list[Any]]] = field(
        default_factory=dict, repr=False
    )
    intensity_cache: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    frame_cache: OrderedDict[str, tuple[tuple[Any, ...], Any]] = field(
        default_factory=OrderedDict, repr=False
    )
    plane_cache: OrderedDict[tuple[float, str, float, float, bool], Rendered] = field(
        default_factory=OrderedDict, repr=False
    )
    image_cache: OrderedDict[tuple[str, str], Any] = field(default_factory=OrderedDict, repr=False)
    cell_cache: dict[tuple[str, int, int], Any] = field(default_factory=dict, repr=False)
    job_folder: str | None = None
    _atlas: Any = field(default=None, repr=False)
    _range: tuple[float, float] | None = field(default=None, repr=False)
    _pixel_sizes: dict[str, float | None] = field(default_factory=dict, repr=False)

    def progress(self, message: str) -> None:
        """Say *message*: through ``emit`` when the host gave one, and always in the log."""
        if self.emit is not None:
            self.emit(message)
        logger.info(message)

    def image_path(self, slice_id: str) -> str:
        """Absolute path of a section image: the file the job lists for it, else
        its name in the image folder."""
        return self.images.get(slice_id) or os.path.join(self.image_folder, slice_id)

    def working_source(self, slice_id: str) -> tuple[Image.Image, float]:
        """``(working copy, file pixels per working pixel)`` of one section.

        Shared: read it, never mutate it in place.
        """
        cached = self.source_cache.get(slice_id)
        if cached is None:
            settings = self.settings.host_preprocessing
            if settings is not None:
                pages, factor = read_working_pages(self.image_path(slice_id))
                blended = host_preprocess(pages, settings).convert("L")
                cached = (normalize_image(blended), factor)
            else:
                cached = read_working_image(self.image_path(slice_id))
            self.source_cache[slice_id] = cached
        return cached

    def kept_file(self, slice_id: str, what: object, suffix: str) -> Path | None:
        """The file the job keeps *what* (anything JSON shows) of section
        *slice_id* in (:class:`KeptFiles`); None without a job folder or an
        image file to read."""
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
                repr(settings.host_preprocessing),
                repr(settings.channel_names),
            ],
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(named.encode("utf-8")).hexdigest()[:32]
        return Path(self.job_folder) / KEPT_FILES.folder / f"{digest}{suffix}"

    def channel_names(self, slice_id: str) -> tuple[str, ...]:
        """The names of one section's raw channels (:meth:`section_channels`),
        from the job's kept file when an earlier process read them."""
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
            write_whole(path, json.dumps(list(names)).encode("utf-8"))
        return names

    def section_channels(self, slice_id: str) -> tuple[tuple[str, ...], list[Any]]:
        """``(names, raw 8-bit planes)`` of one section at working size.

        A single colour file is red/green/blue (``gray`` when the three are
        equal); a multi-page file is one plane per page, named by the host's
        ``inputs["channel_names"]`` when it gave one per page, else ch1, ch2...
        """
        cached = self.channel_cache.get(slice_id)
        if cached is None:
            pages, _factor = read_working_pages(self.image_path(slice_id))
            names = self.settings.channel_names
            listed = None if names is None else list(names)
            cached = channel_planes(pages, listed)
            self.channel_cache[slice_id] = cached
        return cached

    @property
    def atlas(self) -> Any:
        if self._atlas is None:
            self._atlas = self.atlas_loader(self.settings.atlas)
        return self._atlas

    @property
    def brain_scale(self) -> float:
        """The atlas brain's size next to the adult mouse's
        (:func:`langslice.core.atlas.brain_size.brain_scale`): what the
        deformable
        fits and the positioning ruler multiply their distances by."""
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

        The host's pixel size wins when it is given — that is what
        ``--pixel-size-um`` is for — for the whole stack or per file
        (``ImageSettings.file_pixel_sizes_um`` over its
        ``stack_pixel_size_um``); otherwise the file's own tags answer
        (:func:`langslice.core.sections.reading.read_pixel_size_um`). ``(None,
        "")`` when nothing says; the caller then reports the section as
        uncalibrated.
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


def write_whole(path: Path, data: bytes) -> None:
    """Write *data* to *path* whole or not at all, so a reader in another
    process never sees half a file; a failure leaves no file and is not an
    error (a kept file is only ever a shortcut)."""
    part = path.with_name(f"{path.name}.{os.getpid()}.{id(data)}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data)
        os.replace(part, path)
    except OSError:
        part.unlink(missing_ok=True)
