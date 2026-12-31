"""Loading a BrainGlobe atlas once per process as LangSlice holds it (:class:`HeldAtlas`), and
its extent along a slicing axis.

Importing ``brainglobe_atlasapi`` loads dask, pandas, xarray and an S3 client: a second and a half
and about 140 MB in every process that opens an atlas. What LangSlice reads of an atlas is small
(its name, its grid, its region table and three volumes), so the process that loads an atlas
through BrainGlobe writes those facts into the atlas cache (:func:`remember`), and a later process
reads them from there (:func:`remembered`) while the files BrainGlobe read them from are
unchanged. BrainGlobe's own object is made only when a volume is not in the cache yet.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np

from langslice.core.atlas.disk_cache import cache_root, cached_volume
from langslice.core.space import Plane, atlas_space_context, slice_axis_index
from langslice.runtime.files import atomic_file

logger = logging.getLogger(__name__)

FORMAT = 1
MESH_KEYS = ("mesh", "mesh_filename")
CONFIG_DIR_ENV = "BRAINGLOBE_CONFIG_DIR"
ATLAS_LOCK_TIMEOUT_S = 3600.0


@dataclass(frozen=True)
class BrainGlobeFacts:
    """What LangSlice reads of a BrainGlobe atlas besides its volumes: BrainGlobe's
    ``atlas_name``, ``orientation``, ``resolution``, ``shape`` and ``metadata`` as they are, each
    region's record of ``structures`` without its mesh, and the names of its
    ``additional_references``.
    """

    atlas_name: str
    orientation: str
    resolution: tuple[float, ...]
    shape: tuple[int, ...]
    metadata: dict[str, Any]
    structures: tuple[dict[str, Any], ...]
    additional_references: tuple[str, ...]


@dataclass(frozen=True)
class Source:
    """What BrainGlobe read an atlas's facts from, as the disk held it.

    *files* are BrainGlobe's configuration file, the atlas's manifest and its terminology, each
    ``(path, modification time in nanoseconds, size)``; *versions* lists *folder*, the folder
    BrainGlobe keeps the atlas's versions in; *config_dir* is ``BRAINGLOBE_CONFIG_DIR``. Kept
    facts hold while a process finds all of it the same: a new version of the atlas, an edited
    file or another BrainGlobe folder sends it back to BrainGlobe.
    """

    files: tuple[tuple[str, int, int], ...]
    folder: str
    versions: tuple[str, ...]
    config_dir: str | None

    @classmethod
    def now(cls, files: Iterable[str], folder: str) -> Source | None:
        """The source as the disk holds it now; None when a file or the folder is not there."""
        try:
            held = tuple(_stat(path) for path in files)
            versions = tuple(sorted(os.listdir(folder)))
        except OSError:
            return None
        return cls(held, folder, versions, os.environ.get(CONFIG_DIR_ENV))


def _stat(path: str) -> tuple[str, int, int]:
    held = os.stat(path)
    return path, int(held.st_mtime_ns), int(held.st_size)


def facts_of(atlas: Any) -> BrainGlobeFacts:
    """The facts of *atlas*, BrainGlobe's own object."""
    extra = getattr(atlas, "additional_references", None)
    return BrainGlobeFacts(
        atlas_name=str(atlas.atlas_name),
        orientation=str(atlas.orientation),
        resolution=tuple(atlas.resolution),
        shape=tuple(atlas.shape),
        metadata=dict(atlas.metadata),
        structures=tuple(
            {key: record[key] for key in record if key not in MESH_KEYS}
            for record in atlas.structures.values()
        ),
        additional_references=tuple(str(name) for name in (extra.keys() if extra else ())),
    )


def _facts_path(atlas_name: str) -> Path | None:
    root = cache_root()
    if root is None:
        return None
    return root / "facts" / (re.sub(r"[^A-Za-z0-9._-]", "_", atlas_name) + ".json")


def remember(facts: BrainGlobeFacts, source: Source) -> None:
    """Keep *facts*, read from *source*, in the atlas cache.

    Nothing is kept where the cache is off, the folder cannot be written, or a fact does not read
    back from JSON as it is (BrainGlobe then answers in every process).
    """
    path = _facts_path(facts.atlas_name)
    if path is None:
        return
    try:
        text = json.dumps({"format": FORMAT, "source": asdict(source), "facts": asdict(facts)})
        if _facts(json.loads(text)["facts"]) != facts:
            logger.warning("atlas cache: the facts of %s are not kept (not JSON)", path.stem)
            return
        with atomic_file(path, "w") as handle:
            handle.write(text)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)


def remembered(atlas_name: str) -> BrainGlobeFacts | None:
    """The facts kept of *atlas_name*; None when none are kept, or what they were read from
    changed since (:class:`Source`)."""
    path = _facts_path(atlas_name)
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            kept = json.load(handle)
        if kept.get("format") != FORMAT:
            return None
        source = _source(kept["source"])
        if Source.now((path for path, _, _ in source.files), source.folder) != source:
            return None
        return _facts(kept["facts"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.warning("atlas cache: not reading %s (%s)", path, exc)
        return None


def _source(kept: dict[str, Any]) -> Source:
    return Source(
        files=tuple((str(path), int(changed), int(size)) for path, changed, size in kept["files"]),
        folder=str(kept["folder"]),
        versions=tuple(str(name) for name in kept["versions"]),
        config_dir=None if kept["config_dir"] is None else str(kept["config_dir"]),
    )


def _facts(kept: dict[str, Any]) -> BrainGlobeFacts:
    return BrainGlobeFacts(
        atlas_name=str(kept["atlas_name"]),
        orientation=str(kept["orientation"]),
        resolution=tuple(kept["resolution"]),
        shape=tuple(kept["shape"]),
        metadata=dict(kept["metadata"]),
        structures=tuple(dict(record) for record in kept["structures"]),
        additional_references=tuple(str(name) for name in kept["additional_references"]),
    )


class _References(Mapping[str, Any]):
    """An atlas's additional references by name, each volume read from BrainGlobe when asked."""

    def __init__(self, names: tuple[str, ...], brainglobe: Callable[[], Any]) -> None:
        self._names = names
        self._brainglobe = brainglobe

    def __getitem__(self, name: str) -> Any:
        if name not in self._names:
            raise KeyError(name)
        return self._brainglobe().additional_references[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


class HeldAtlas:
    """A BrainGlobe atlas from its :class:`BrainGlobeFacts`: what LangSlice reads of
    ``brainglobe_atlasapi``'s ``BrainGlobeAtlas``, without making one.

    ``atlas_name``, ``orientation``, ``resolution``, ``shape`` and ``metadata`` are BrainGlobe's.
    ``structures`` is ``{id: record}`` in BrainGlobe's order, each record BrainGlobe's without
    its mesh. ``template``, ``annotation`` and ``hemispheres`` are the whole volumes, read only:
    memory-mapped from the atlas cache, read from BrainGlobe's object and saved there the first
    time. ``additional_references`` maps each name to its volume. BrainGlobe's object (*made*
    when one exists already, else made by *brainglobe* when a volume is read from it) keeps every
    volume it read in memory, so it is let go once a volume read from it is in the cache.
    """

    def __init__(
        self, facts: BrainGlobeFacts, brainglobe: Callable[[], Any], made: Any = None
    ) -> None:
        self.atlas_name = facts.atlas_name
        self.orientation = facts.orientation
        self.resolution = facts.resolution
        self.shape = facts.shape
        self.metadata = facts.metadata
        self.structures = {int(record["id"]): record for record in facts.structures}
        self.additional_references = _References(facts.additional_references, self.brainglobe)
        self._make = brainglobe
        self._made: Any = made
        self._lock = threading.RLock()

    def brainglobe(self) -> Any:
        """BrainGlobe's own atlas object, made when there is none."""
        with self._lock:
            if self._made is None:
                self._made = self._make()
            return self._made

    def _volume(self, name: str) -> np.ndarray:
        read: list[str] = []

        def build() -> np.ndarray:
            read.append(name)
            made = self.brainglobe()
            with atlas_lock(self.atlas_name):
                return np.asarray(getattr(made, name))

        volume = cached_volume(self, name, build)
        if read and isinstance(volume, np.memmap):
            with self._lock:
                self._made = None
        return volume

    @property
    def template(self) -> np.ndarray:
        """The template volume."""
        return self._volume("template")

    @property
    def annotation(self) -> np.ndarray:
        """The annotation volume: each voxel's region id."""
        return self._volume("annotation")

    @property
    def hemispheres(self) -> np.ndarray:
        """The hemispheres volume."""
        return self._volume("hemispheres")


@contextlib.contextmanager
def atlas_lock(atlas_name: str) -> Iterator[None]:
    """Hold the machine-wide lock of *atlas_name*: one process reads from BrainGlobe at a time."""
    from filelock import FileLock

    folder = Path.home() / ".cache" / "langslice" / "atlas-locks"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / f"{atlas_name}.lock"), timeout=ATLAS_LOCK_TIMEOUT_S):
        yield


def _brainglobe(atlas_name: str) -> Any:
    """BrainGlobe's own object of *atlas_name*, made by one process at a time, without asking
    the network for a newer version (``brainglobe update`` installs one)."""
    from brainglobe_atlasapi import BrainGlobeAtlas

    with contextlib.redirect_stdout(sys.stderr), atlas_lock(atlas_name):
        return BrainGlobeAtlas(cast(Any, atlas_name), check_latest=False)


def _source_of(atlas: Any) -> Source | None:
    """What BrainGlobe read the facts of *atlas* (its own object) from; None when it cannot be
    told, and the facts are then not kept."""
    from brainglobe_atlasapi import config as bg_config
    from brainglobe_atlasapi.descriptors import V3_TERMINOLOGY_NAME

    try:
        manifest = Path(atlas.brainglobe_dir) / atlas.local_full_name
        terminology = (
            Path(atlas.root_dir)
            / atlas.metadata["terminology"]["location"][1:]
            / V3_TERMINOLOGY_NAME
        )
    except (AttributeError, KeyError, TypeError, IndexError):
        return None
    return Source.now(
        (str(bg_config.CONFIG_PATH), str(manifest), str(terminology)), str(manifest.parent.parent)
    )


@lru_cache(maxsize=64)
def load_atlas(name: str) -> HeldAtlas:
    """The BrainGlobe atlas *name*, loaded once per process; the first load on a machine
    downloads it when it is not installed. Read from the facts kept in the atlas cache, without
    importing ``brainglobe_atlasapi``, when they are there; else BrainGlobe loads it and its facts
    are kept for the next process. ``ValueError`` for an atlas BrainGlobe cannot load.
    """
    atlas_name = name.strip()
    kept = remembered(atlas_name)
    if kept is not None:
        return HeldAtlas(kept, lambda: _brainglobe(atlas_name))
    try:
        atlas = _brainglobe(atlas_name)
    except Exception as exc:
        raise ValueError(f"Atlas '{atlas_name}' not found or failed to load: {exc}") from exc
    facts = facts_of(atlas)
    source = _source_of(atlas)
    if source is not None:
        remember(facts, source)
    return HeldAtlas(facts, lambda: _brainglobe(atlas_name), made=atlas)


def get_position_range_mm(atlas: Any, *, plane: Plane = "coronal") -> tuple[float, float]:
    """``(0, last)``: the positions of the first and last voxel planes along *plane*'s
    normal axis, atlas millimetres."""
    context = atlas_space_context(atlas)
    axis = slice_axis_index(context, plane)
    return 0.0, (context.shape[axis] - 1) * (context.resolution_um[axis] / 1000.0)
