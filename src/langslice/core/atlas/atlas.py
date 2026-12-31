"""The atlas a job registers to (:class:`BrainAtlas`), loaded once per process by
:func:`load_atlas`. Importing ``brainglobe_atlasapi`` costs 1.5 s and 140 MB, so the atlas cache
(``~/.langslice/atlas-cache``, or ``LANGSLICE_ATLAS_CACHE``; ``off``) keeps an atlas's facts and
volumes for later processes while BrainGlobe's files are unchanged."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import math
import os
import re
import shutil
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, ValidationError
from scipy import ndimage
from typing_extensions import TypedDict

from langslice.core.atlas.ontology import Ontology
from langslice.core.space import AtlasSpaceContext, Plane, slice_axis_index, space_context
from langslice.runtime.files import atomic_file, replace_file

logger = logging.getLogger(__name__)

CACHE_ENV = "LANGSLICE_ATLAS_CACHE"
CONFIG_DIR_ENV = "BRAINGLOBE_CONFIG_DIR"
CACHE_FORMAT = 2
LOCK_TIMEOUT_S = 3600.0
VOLUMES = frozenset({"template", "annotation", "hemispheres"})
TEMPLATE = "template"
NISSL = "nissl"
BORROWED_NISSL = "ccfv3augmented_nissl"
AUGMENTED_ATLAS = "ccfv3augmented_mouse_25um"
AUGMENTED_VOXEL_MM = 0.025
AUGMENTED_AP_OFFSET_MM = 0.35
CCFV3_EXTENT_MM = (13.2, 8.0, 11.4)
CCFV3_SPACES = frozenset({"allen-adult-mouse-ccf-space", "allen_mouse-space"})
DETAILS_FILE = Path(__file__).with_name("brainglobe_atlas_details.json")
REFERENCE_VOLUME_MM3 = 505.4
SCALE_STEP = 0.05
SAMPLE_UM = 100.0
affine_transform: Callable[..., object] = vars(ndimage)["affine_transform"]
spline_filter: Callable[..., object] = vars(ndimage)["spline_filter"]
open_memmap: Callable[..., np.memmap] = vars(np.lib.format)["open_memmap"]
"""SciPy's resampling and spline prefilter and NumPy's ``.npy`` memory map, typed: they write
into a given array, which their own signatures do not allow."""


class Structure(TypedDict):
    """One region as BrainGlobe lists it, without its mesh."""

    id: int
    acronym: str
    name: str
    structure_id_path: list[int]
    rgb_triplet: list[int]


class BrainGlobeFacts(BaseModel):
    """What LangSlice reads of a BrainGlobe atlas besides its volumes, kept as its facts file;
    kept facts hold while :func:`stamp` of *sources* is *stamp*."""

    model_config = ConfigDict(frozen=True)

    format: Literal[2] = 2
    atlas_name: str
    version: str | None = None
    orientation: str
    resolution: tuple[float, float, float]
    shape: tuple[int, int, int]
    species: str = "mouse"
    symmetric: bool = True
    coordinate_space: str | None = None
    structures: tuple[Structure, ...] = ()
    references: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    stamp: str | None = None


Build = Callable[[Path | None], np.ndarray]


class BrainGlobeAtlas(Protocol):
    """What LangSlice reads of BrainGlobe's atlas object."""

    atlas_name: str
    orientation: str
    resolution: tuple[float, float, float]
    shape: tuple[int, int, int]
    metadata: dict[str, Any]
    structures: Mapping[int, Mapping[str, object]]
    additional_references: Mapping[str, np.ndarray]
    brainglobe_dir: Path
    root_dir: Path
    local_full_name: str | None


@dataclass(frozen=True, eq=False)
class BrainAtlas:
    """A BrainGlobe atlas: its *facts*, and its volumes by name (``template``, ``annotation``,
    ``hemispheres``, a reference) from *read*, each held once read and kept in the *cache*
    folder when there is one (:func:`load_atlas`, :meth:`from_arrays`)."""

    facts: BrainGlobeFacts
    read: Callable[[str], np.ndarray] = field(repr=False)
    cache: Path | None = None
    held: dict[str, np.ndarray] = field(default_factory=dict[str, np.ndarray], repr=False)

    @classmethod
    def from_arrays(cls, facts: BrainGlobeFacts, volumes: Mapping[str, np.ndarray]) -> BrainAtlas:
        """An atlas of *volumes* in memory (tests, offline hosts)."""
        return cls(facts, dict(volumes).__getitem__)

    @property
    def atlas_name(self) -> str:
        """BrainGlobe's name of the atlas, such as ``allen_mouse_25um``."""
        return self.facts.atlas_name

    @property
    def orientation(self) -> str:
        """BrainGlobe's three-letter axis order, such as ``asr``."""
        return self.facts.orientation

    @property
    def resolution(self) -> tuple[float, float, float]:
        """Micrometres per voxel along each axis."""
        return self.facts.resolution

    @property
    def shape(self) -> tuple[int, int, int]:
        """Voxels along each axis."""
        return self.facts.shape

    @cached_property
    def structures(self) -> dict[int, Structure]:
        """Every region's record by id, in BrainGlobe's order."""
        return {int(record["id"]): record for record in self.facts.structures}

    @cached_property
    def space(self) -> AtlasSpaceContext:
        """The atlas's axes (:func:`~langslice.core.space.space_context`)."""
        return space_context(self.atlas_name, self.orientation, self.shape, self.resolution)

    @cached_property
    def ontology(self) -> Ontology:
        """The region hierarchy."""
        return Ontology.build(self)

    @property
    def template(self) -> np.ndarray:
        """The template volume."""
        return self.volume(TEMPLATE)

    @property
    def annotation(self) -> np.ndarray:
        """Each voxel's region id."""
        return self.volume("annotation")

    @property
    def hemispheres(self) -> np.ndarray:
        """BrainGlobe's hemispheres volume."""
        return self.volume("hemispheres")

    def volume(self, name: str, build: Build | None = None) -> np.ndarray:
        """The volume *name*: held, else kept in the cache, else read (or made by *build*, given
        the cache file, which it may write itself)."""
        held = self.held.get(name)
        if held is None:
            path = None if self.cache is None else self.cache / f"{_safe(name)}.npy"
            held = self.held[name] = _kept(path, build or (lambda _path: self.read(name)))
        return held

    def written(
        self, name: str, dtype: npt.DTypeLike, fill: Callable[[np.ndarray], object]
    ) -> np.ndarray:
        """The atlas-shaped *dtype* volume *name* that *fill* writes, made in its cache file when
        the disk has room, so a 10 um atlas's copy is never whole in memory."""
        return self.volume(name, lambda path: _filled(path, self.shape, np.dtype(dtype), fill))

    @cached_property
    def images(self) -> tuple[str, ...]:
        """``template``, the references, :data:`BORROWED_NISSL` where the atlas takes the
        augmented atlas's Nissl, then the alias :data:`NISSL` (:attr:`nissl`)."""
        extent = np.asarray(self.shape) * np.asarray(self.resolution) / 1000.0
        borrows = (
            self.facts.coordinate_space in (None, *CCFV3_SPACES)
            and self.orientation == "asr"
            and self.atlas_name != AUGMENTED_ATLAS
            and bool(np.allclose(extent, CCFV3_EXTENT_MM, atol=0.026))
        )
        borrowed = (BORROWED_NISSL,) if borrows else ()
        return (TEMPLATE, *self.facts.references, *borrowed, NISSL)

    @cached_property
    def nissl(self) -> str:
        """The image :data:`NISSL` stands for: the borrowed Nissl, the augmented atlas's
        template, a reference named ``*nissl*``, else ``template``."""
        if BORROWED_NISSL in self.images:
            return BORROWED_NISSL
        if self.atlas_name == AUGMENTED_ATLAS:
            return TEMPLATE
        return next((name for name in self.images[:-1] if "nissl" in name.lower()), TEMPLATE)

    def image_name(self, name: str) -> str:
        """*name* as a real image of the atlas; ``ValueError`` names the images it has."""
        if name == NISSL:
            return self.nissl
        if name not in self.images:
            listed = ", ".join(self.images)
            raise ValueError(f"{self.atlas_name} has no image {name!r}; its images: {listed}")
        return name

    def image(self, name: str) -> np.ndarray:
        """The atlas image *name* (one of :attr:`images`) on the atlas grid."""
        name = self.image_name(name)
        if name != BORROWED_NISSL:
            return self.volume(name)
        source = load_atlas(AUGMENTED_ATLAS).template
        step = np.asarray(self.resolution) / 1000.0 / AUGMENTED_VOXEL_MM
        offset = 0.5 * step - 0.5 + np.array([AUGMENTED_AP_OFFSET_MM / AUGMENTED_VOXEL_MM, 0, 0])

        def borrow(out: np.ndarray) -> None:
            affine_transform(
                source, np.diag(step), offset=offset, output_shape=self.shape, order=1, output=out
            )
            out[self.annotation == 0] = 0

        return self.written(BORROWED_NISSL, source.dtype, borrow)

    def spline(self, name: str) -> np.ndarray:
        """The cubic spline coefficients of the atlas image *name*, kept in the atlas cache."""
        image = self.image(name)
        return self.written(
            f"{name}_spline3",
            np.float32,
            lambda out: spline_filter(image, order=3, mode="constant", output=out),
        )

    def peak(self, name: str) -> float:
        """The brightest voxel of the atlas image *name*, kept in the atlas cache."""
        image = self.image(name)
        peak = self.volume(f"{name}_peak", lambda _path: np.array([np.max(image, initial=0.0)]))
        return float(peak[0])


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def cache_root() -> Path | None:
    """The atlas cache folder; None when ``LANGSLICE_ATLAS_CACHE`` turns it off."""
    value = os.environ.get(CACHE_ENV, "on").strip()
    if value.lower() in {"1", "on", "true", "yes"}:
        return Path.home() / ".langslice" / "atlas-cache"
    return None if value.lower() in {"", "0", "off", "none", "false", "no"} else Path(value)


def _kept(path: Path | None, build: Build) -> np.ndarray:
    """The volume kept at *path*, memory-mapped; else *build*'s, saved there unless *build*
    wrote it itself (and gave back its memory map)."""
    if path is not None:
        try:
            return np.load(path, mmap_mode="r")
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.warning("atlas cache: rebuilding %s (%s)", path, exc)
    array = build(path)
    if path is None or isinstance(array, np.memmap):
        return array
    try:
        with atomic_file(path) as handle:
            np.save(handle, np.ascontiguousarray(array))
        return np.load(path, mmap_mode="r")
    except OSError as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)
        return array


def _filled(
    path: Path | None,
    shape: tuple[int, int, int],
    dtype: np.dtype[np.generic],
    fill: Callable[[np.ndarray], object],
) -> np.ndarray:
    """A *shape* *dtype* volume that *fill* writes: into a new file at *path* when its disk has
    room for it twice over, else (or when the file cannot be made) in memory."""
    if path is not None:
        try:
            kept = _filled_file(path, shape, dtype, fill)
        except OSError as exc:
            logger.warning("atlas cache: could not write %s (%s)", path, exc)
        else:
            return kept
    volume = np.empty(shape, dtype)
    fill(volume)
    return volume


def _filled_file(
    path: Path,
    shape: tuple[int, int, int],
    dtype: np.dtype[np.generic],
    fill: Callable[[np.ndarray], object],
) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < 2 * math.prod(shape) * dtype.itemsize:
        raise OSError(errno.ENOSPC, "no room for the volume twice over", str(path.parent))
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        written = open_memmap(part, "w+", dtype, shape)
        fill(written)
        written.flush()
        del written
        replace_file(part, path)
    finally:
        part.unlink(missing_ok=True)
    return np.load(path, mmap_mode="r")


def stamp(sources: Sequence[str]) -> str | None:
    """How the disk holds *sources* now, with ``BRAINGLOBE_CONFIG_DIR``; None when one is gone."""
    try:
        held = [
            (path, Path(path).stat().st_mtime_ns, Path(path).stat().st_size) for path in sources
        ]
    except OSError:
        return None
    return json.dumps([held, os.environ.get(CONFIG_DIR_ENV)])


@contextlib.contextmanager
def atlas_lock(atlas_name: str) -> Generator[None]:
    """Hold the machine-wide lock of *atlas_name*: one process reads BrainGlobe at a time."""
    from filelock import FileLock

    folder = Path.home() / ".cache" / "langslice" / "atlas-locks"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / f"{atlas_name}.lock"), timeout=LOCK_TIMEOUT_S):
        yield


def brainglobe_atlas(atlas_name: str) -> BrainGlobeAtlas:
    """BrainGlobe's object of *atlas_name* (any name BrainGlobe can download, which its own
    list of names may lag), not asking the network for a newer version."""
    import brainglobe_atlasapi

    make: Callable[..., BrainGlobeAtlas] = vars(brainglobe_atlasapi)["BrainGlobeAtlas"]
    with contextlib.redirect_stdout(sys.stderr), atlas_lock(atlas_name):
        return make(atlas_name, check_latest=False)


def brainglobe_sources(made: BrainGlobeAtlas) -> tuple[str, ...]:
    """The files BrainGlobe read *made*'s facts from and its versions folder; () when unknown."""
    from brainglobe_atlasapi import config
    from brainglobe_atlasapi.descriptors import V3_TERMINOLOGY_NAME

    try:
        manifest = Path(made.brainglobe_dir) / str(made.local_full_name)
        terms = Path(made.root_dir) / str(made.metadata["terminology"]["location"])[1:]
    except (AttributeError, KeyError, TypeError, IndexError):
        return ()
    files = (config.CONFIG_PATH, manifest, terms / V3_TERMINOLOGY_NAME, manifest.parent.parent)
    return tuple(str(path) for path in files)


def _kept_facts(path: Path | None) -> BrainGlobeFacts | None:
    if path is None:
        return None
    try:
        facts = BrainGlobeFacts.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValidationError) as exc:
        logger.warning("atlas cache: not reading %s (%s)", path, exc)
        return None
    return facts if facts.stamp is not None and stamp(facts.sources) == facts.stamp else None


def _read_facts(atlas_name: str) -> tuple[BrainGlobeFacts, BrainGlobeAtlas]:
    """The facts of *atlas_name* read through BrainGlobe, and BrainGlobe's object;
    ``ValueError`` when BrainGlobe cannot load it."""
    try:
        made = brainglobe_atlas(atlas_name)
    except Exception as exc:
        raise ValueError(f"Atlas '{atlas_name}' not found or failed to load: {exc}") from exc
    metadata, sources = made.metadata, brainglobe_sources(made)
    space = metadata.get("coordinate_space")
    facts = BrainGlobeFacts.model_validate(
        {
            "atlas_name": made.atlas_name,
            "version": None if metadata.get("version") is None else str(metadata["version"]),
            "orientation": made.orientation,
            "resolution": made.resolution,
            "shape": made.shape,
            "species": metadata.get("species", "mouse"),
            "symmetric": metadata.get("symmetric", True) is not False,
            "coordinate_space": (space.get("name") or None) if isinstance(space, dict) else None,
            "structures": [
                {key: record[key] for key in Structure.__annotations__}
                for record in made.structures.values()
            ],
            "references": [str(key) for key in made.additional_references or ()],
            "sources": sources,
            "stamp": stamp(sources) if sources else None,
        }
    )
    return facts, made


@lru_cache(maxsize=64)
def load_atlas(name: str) -> BrainAtlas:
    """The BrainGlobe atlas *name*, once per process (downloaded the first time on a machine),
    from its kept facts when BrainGlobe's files are unchanged; BrainGlobe's object is let go
    after each read when the cache keeps the volumes. ``ValueError`` when BrainGlobe cannot
    load it."""
    atlas_name = name.strip()
    root = cache_root()
    path = None if root is None else root / f"{_safe(atlas_name)}.json"
    facts, made = _kept_facts(path), list[BrainGlobeAtlas]()
    if facts is None:
        facts, first = _read_facts(atlas_name)
        made.append(first)
        if path is not None and facts.stamp is not None:
            try:
                with atomic_file(path, "w") as handle:
                    handle.write(facts.model_dump_json())
            except OSError as exc:
                logger.warning("atlas cache: could not save %s (%s)", path, exc)
    folder = None
    if root is not None and facts.version is not None:
        folder = root / _safe(f"{atlas_name}_v{facts.version}") / f"format{CACHE_FORMAT}"

    def read(volume: str) -> np.ndarray:
        source = made.pop() if made else brainglobe_atlas(atlas_name)
        if folder is None:
            made.append(source)
        with atlas_lock(atlas_name):
            if volume in VOLUMES:
                return np.asarray(getattr(source, volume))
            return np.asarray(source.additional_references[volume])

    return BrainAtlas(facts, read, folder)


def get_position_range_mm(atlas: BrainAtlas, *, plane: Plane = "coronal") -> tuple[float, float]:
    """``(0, last)``: the first and last voxel planes along *plane*'s normal, atlas mm."""
    axis = slice_axis_index(atlas.space, plane)
    return 0.0, (atlas.shape[axis] - 1) * (atlas.resolution[axis] / 1000.0)


def brain_scale(atlas: BrainAtlas) -> float:
    """How many times the adult mouse brain's linear size *atlas*'s brain is (1.0 for CCFv3),
    from the annotated volume sampled every :data:`SAMPLE_UM`, to the nearest
    :data:`SCALE_STEP`."""
    steps = [max(1, int(SAMPLE_UM // r)) for r in atlas.resolution]
    voxel_mm3 = float(np.prod(np.asarray(atlas.resolution) * np.asarray(steps) / 1000.0))

    def measure(_path: Path | None) -> np.ndarray:
        sampled = atlas.annotation[tuple(slice(None, None, k) for k in steps)]
        return np.array([float(np.count_nonzero(sampled)) * voxel_mm3], dtype=np.float64)

    volume_mm3 = float(atlas.volume("brain_volume_mm3", measure)[0])
    if not math.isfinite(volume_mm3) or volume_mm3 <= 0:
        raise ValueError(f"An atlas brain volume must be positive, got {volume_mm3!r}")
    ratio = (volume_mm3 / REFERENCE_VOLUME_MM3) ** (1.0 / 3.0)
    return max(SCALE_STEP, round(round(ratio / SCALE_STEP) * SCALE_STEP, 2))


def descriptions() -> dict[str, str]:
    """BrainGlobe's own paragraph on each atlas, by name (``packaging/refresh_atlas_details.py``
    refreshes the file)."""
    try:
        return dict(json.loads(DETAILS_FILE.read_text(encoding="utf-8"))["atlases"])
    except (OSError, ValueError, KeyError):
        return {}
