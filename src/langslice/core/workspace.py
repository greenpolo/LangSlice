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
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.atlas.load import get_position_range_mm, load_atlas
from langslice.core.pictures.frame import Rendered
from langslice.core.sections.reading import (
    IntensityRange,
    TiffSeries,
    WorkingCopy,
    file_size,
    read_pixel_size_um,
    section_file,
    within_edge,
    working_copy,
    working_size,
)
from langslice.core.sections.slides import OriginalScene
from langslice.core.space import Plane, atlas_space_context, slice_axis_ends
from langslice.runtime.files import atomic_file
from langslice.runtime.machine import memory_share_bytes

if TYPE_CHECKING:
    from langslice.core.sections.cells import CellChannel

logger = logging.getLogger(__name__)

PLANES_MEMORY_SHARE = 0.0625


@dataclass(frozen=True)
class ImageSettings:
    """The settings of a job the core reads, and only those."""

    atlas: str
    plane: Plane
    stack_pixel_size_um: float | None
    file_pixel_sizes_um: Mapping[str, float]
    channel_names: tuple[str, ...] | None
    missing_transform: str
    cell_channels: tuple[CellChannel, ...] = ()


@dataclass(frozen=True)
class KeptFiles:
    """Kept files go in *folder* of the job folder; *version* changes every name."""

    folder: str = "cache/renders"
    version: int = 1


KEPT_FILES = KeptFiles()


@dataclass
class Workspace:
    """One job's sections and atlas: what a core operation needs that is not stack state.

    *originals* names the slide scene whose full-resolution pixels a working copy's file
    stands for. Channel planes stay in memory within :data:`PLANES_MEMORY_SHARE` of the free
    memory, the ones read last first.
    """

    settings: ImageSettings
    image_folder: str
    images: dict[str, str] = field(default_factory=dict[str, str])
    originals: dict[str, OriginalScene] = field(default_factory=dict[str, OriginalScene])
    emit: Callable[[str], None] | None = None
    atlas_loader: Callable[[str], Any] = load_atlas
    render_cache: dict[tuple[str, bool, int, int, str], Image.Image] = field(
        default_factory=dict[tuple[str, bool, int, int, str], Image.Image], repr=False
    )
    channel_cache: OrderedDict[str, WorkingCopy] = field(
        default_factory=OrderedDict[str, WorkingCopy], repr=False
    )
    intensity_cache: dict[str, dict[str, IntensityRange]] = field(
        default_factory=dict[str, dict[str, IntensityRange]], repr=False
    )
    frame_cache: OrderedDict[tuple[Any, ...], Any] = field(
        default_factory=OrderedDict[tuple[Any, ...], Any], repr=False
    )
    plane_cache: OrderedDict[tuple[float, str, float, float, bool], Rendered] = field(
        default_factory=OrderedDict[tuple[float, str, float, float, bool], Rendered], repr=False
    )
    image_cache: OrderedDict[tuple[str, str], np.ndarray] = field(
        default_factory=OrderedDict[tuple[str, str], np.ndarray], repr=False
    )
    cell_cache: dict[tuple[str, int, int], Any] = field(
        default_factory=dict[tuple[str, int, int], Any], repr=False
    )
    job_folder: str | None = None
    _atlas: Any = field(default=None, repr=False)
    _range: tuple[float, float] | None = field(default=None, repr=False)
    _pixel_sizes: dict[str, float | None] = field(
        default_factory=dict[str, float | None], repr=False
    )
    _kept_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _working_sizes: dict[str, tuple[tuple[int, int], float]] = field(
        default_factory=dict[str, tuple[tuple[int, int], float]], repr=False
    )

    def progress(self, message: str) -> None:
        """Say *message* through ``emit`` when the host gave one, and in the log."""
        if self.emit is not None:
            self.emit(message)
        logger.info(message)

    def image_path(self, slice_id: str) -> str:
        """The file of a section: the job's listed one, else its name in the image folder."""
        return self.images.get(slice_id) or os.path.join(self.image_folder, slice_id)

    def file_size(self, slice_id: str) -> tuple[int, int]:
        """The section's full-resolution ``(width, height)``: its slide scene's, else its file's."""
        original = self.originals.get(slice_id)
        return original.size if original is not None else file_size(self.image_path(slice_id))

    def working_size(self, slice_id: str) -> tuple[tuple[int, int], float]:
        """``((width, height), file pixels per working pixel)`` of a section's working copy,
        from its header; a working copy's file pixels are its slide scene's."""
        held = self._working_sizes.get(slice_id)
        if held is None:
            held = working_size(self.image_path(slice_id))
            original = self.originals.get(slice_id)
            if original is not None:
                found = section_file(self.image_path(slice_id))
                plain = isinstance(found, TiffSeries) and found.plain
                size = held[0] if plain else within_edge(original.size)
                held = (size, original.size[0] / float(size[0]))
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
        named = json.dumps(
            [
                KEPT_FILES.version,
                slice_id,
                what,
                held.st_size,
                held.st_mtime_ns,
                repr(self.settings.channel_names),
            ],
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(named.encode("utf-8")).hexdigest()[:32]
        return Path(self.job_folder) / KEPT_FILES.folder / f"{digest}{suffix}"

    def channel_names(self, slice_id: str) -> tuple[str, ...]:
        """A section's raw channel names, from the kept file when an earlier process read them."""
        cached = self.channel_cache.get(slice_id)
        if cached is not None:
            return cached.names
        path = self.kept_file(slice_id, "channel names", ".json")
        if path is not None and path.exists():
            with contextlib.suppress(OSError, ValueError):
                listed: object = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(listed, list) and all(isinstance(name, str) for name in listed):
                    return tuple(str(name) for name in listed)
        names = self.working_copy(slice_id).names
        if path is not None:
            with contextlib.suppress(OSError), atomic_file(path) as handle:
                handle.write(json.dumps(list(names)).encode("utf-8"))
        return names

    def section_channels(self, slice_id: str) -> tuple[tuple[str, ...], list[np.ndarray]]:
        """``(names, raw 8-bit planes)`` of one section at working size."""
        held = self.working_copy(slice_id)
        return held.names, held.planes

    def intensity_ranges(self, slice_id: str) -> dict[str, IntensityRange]:
        """Each raw channel's map from file intensities to its working plane."""
        held = self.intensity_cache.get(slice_id)
        return held if held is not None else self.working_copy(slice_id).ranges

    def working_copy(self, slice_id: str) -> WorkingCopy:
        """A section's :class:`WorkingCopy`, its channels named as the host's settings say."""
        cache = self.channel_cache
        with self._kept_lock:
            held = cache.get(slice_id)
            if held is not None:
                cache.move_to_end(slice_id)
                return held
        held = working_copy(self.image_path(slice_id), self.settings.channel_names)
        self.intensity_cache[slice_id] = held.ranges
        with self._kept_lock:
            cache[slice_id] = held
            cache.move_to_end(slice_id)
            room = memory_share_bytes(PLANES_MEMORY_SHARE)
            while len(cache) > 1 and sum(_planes_bytes(kept) for kept in cache.values()) > room:
                cache.popitem(last=False)
        return held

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
        """``(micrometres per FILE pixel, source)``: the host's (per file over the stack's),
        else the file's own tags; ``(None, "")`` when nothing says."""
        host = self.settings.file_pixel_sizes_um.get(slice_id, self.settings.stack_pixel_size_um)
        if host is not None:
            return host, "host"
        if slice_id not in self._pixel_sizes:
            original = self.originals.get(slice_id)
            self._pixel_sizes[slice_id] = (
                read_pixel_size_um(self.image_path(slice_id))
                if original is None
                else original.pixel_size_um
            )
        from_file = self._pixel_sizes[slice_id]
        return (from_file, "file") if from_file else (None, "")

    @property
    def species(self) -> str:
        metadata = getattr(self.atlas, "metadata", None)
        return str((metadata or {}).get("species", "mouse"))


def _planes_bytes(held: WorkingCopy) -> int:
    return sum(int(plane.nbytes) for plane in held.planes)
