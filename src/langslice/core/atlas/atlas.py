"""The atlas a job registers to (:class:`BrainAtlas`), loaded once per process by
:func:`load_atlas`. Importing ``brainglobe_atlasapi`` costs 1.5 s and 140 MB, so the atlas cache
(``~/.langslice/atlas-cache``, or ``LANGSLICE_ATLAS_CACHE``; ``off``) keeps an atlas's facts and
volumes for later processes while BrainGlobe's files are unchanged."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError
from scipy import ndimage
from typing_extensions import TypedDict

from langslice.core.atlas.ontology import Ontology
from langslice.core.space import AtlasSpaceContext, Plane, slice_axis_index, space_context
from langslice.runtime.files import atomic_file

logger = logging.getLogger(__name__)

CACHE_ENV = "LANGSLICE_ATLAS_CACHE"
CONFIG_DIR_ENV = "BRAINGLOBE_CONFIG_DIR"
CACHE_FORMAT = 2
LOCK_TIMEOUT_S = 3600.0
TEMPLATE = "template"
NISSL = "nissl"
BORROWED_NISSL = "ccfv3augmented_nissl"
AUGMENTED_ATLAS = "ccfv3augmented_mouse_25um"
AUGMENTED_VOXEL_MM = 0.025
AUGMENTED_AP_OFFSET_MM = 0.35
CCFV3_EXTENT_MM = (13.2, 8.0, 11.4)
CCFV3_SPACES = frozenset({"allen-adult-mouse-ccf-space", "allen_mouse-space"})
REFERENCE_VOLUME_MM3 = 505.4
SCALE_STEP = 0.05
SAMPLE_UM = 100.0


class Structure(TypedDict):
    """One region as BrainGlobe lists it, without its mesh."""

    id: int
    acronym: str
    name: str
    structure_id_path: list[int]
    rgb_triplet: list[int]


class BrainGlobeFacts(BaseModel):
    """What LangSlice reads of a BrainGlobe atlas besides its volumes, kept as its facts file.

    Kept facts hold while :func:`stamp` of *sources* (BrainGlobe's files and the atlas's versions
    folder) is *stamp*."""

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

    def volume(self, name: str, build: Callable[[], np.ndarray] | None = None) -> np.ndarray:
        """The volume *name*: held, else kept in the cache, else read (or made by *build*)."""
        held = self.held.get(name)
        if held is None:
            held = self.held[name] = _kept(self.cache, name, build or (lambda: self.read(name)))
        return held


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def cache_root() -> Path | None:
    """The atlas cache folder; None when ``LANGSLICE_ATLAS_CACHE`` turns it off."""
    value = os.environ.get(CACHE_ENV, "on").strip()
    if value.lower() in {"1", "on", "true", "yes"}:
        return Path.home() / ".langslice" / "atlas-cache"
    return None if value.lower() in {"", "0", "off", "none", "false", "no"} else Path(value)


def _kept(folder: Path | None, name: str, build: Callable[[], np.ndarray]) -> np.ndarray:
    """The volume kept as *name* in *folder*, memory-mapped; else *build*'s, saved there."""
    path = None if folder is None else folder / f"{_safe(name)}.npy"
    if path is None:
        return build()
    try:
        return np.load(path, mmap_mode="r")
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        logger.warning("atlas cache: rebuilding %s (%s)", path, exc)
    array = build()
    try:
        with atomic_file(path) as handle:
            np.save(handle, np.ascontiguousarray(array))
        return np.load(path, mmap_mode="r")
    except OSError as exc:
        logger.warning("atlas cache: could not save %s (%s)", path, exc)
        return array


def stamp(sources: Sequence[str]) -> str | None:
    """How the disk holds *sources* now, with ``BRAINGLOBE_CONFIG_DIR``; None when one is gone."""
    try:
        held = [(path, os.stat(path).st_mtime_ns, os.stat(path).st_size) for path in sources]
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


def _brainglobe_class() -> Callable[..., Any]:
    """BrainGlobe's atlas class, which takes any atlas name BrainGlobe can download."""
    from brainglobe_atlasapi import BrainGlobeAtlas

    return BrainGlobeAtlas


def brainglobe_atlas(atlas_name: str) -> Any:
    """BrainGlobe's own object of *atlas_name*, not asking the network for a newer version."""
    with contextlib.redirect_stdout(sys.stderr), atlas_lock(atlas_name):
        return _brainglobe_class()(atlas_name, check_latest=False)


def brainglobe_sources(made: Any) -> tuple[str, ...]:
    """The files BrainGlobe read *made*'s facts from and its versions folder; () when unknown."""
    from brainglobe_atlasapi import config
    from brainglobe_atlasapi.descriptors import V3_TERMINOLOGY_NAME

    try:
        manifest = Path(made.brainglobe_dir) / made.local_full_name
        terms = Path(made.root_dir) / made.metadata["terminology"]["location"][1:]
    except (AttributeError, KeyError, TypeError, IndexError):
        return ()
    files = (config.CONFIG_PATH, manifest, terms / V3_TERMINOLOGY_NAME, manifest.parent.parent)
    return tuple(str(path) for path in files)


def facts_of(made: Any, sources: tuple[str, ...] = ()) -> BrainGlobeFacts:
    """The facts of BrainGlobe's object *made*, read from *sources*."""
    metadata: dict[str, Any] = dict(made.metadata)
    space = metadata.get("coordinate_space")
    return BrainGlobeFacts.model_validate(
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


class _BrainGlobe:
    """Reads volumes from BrainGlobe's object of one atlas, made when first needed; with
    *let_go* the object is dropped after each read, since the atlas cache keeps the volume."""

    def __init__(self, name: str, made: Any = None, *, let_go: bool) -> None:
        self.name, self.made, self.let_go = name, made, let_go

    def volume(self, name: str) -> np.ndarray:
        made = self.made if self.made is not None else brainglobe_atlas(self.name)
        self.made = None if self.let_go else made
        with atlas_lock(self.name):
            if name in ("template", "annotation", "hemispheres"):
                return np.asarray(getattr(made, name))
            return np.asarray(made.additional_references[name])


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


@lru_cache(maxsize=64)
def load_atlas(name: str) -> BrainAtlas:
    """The BrainGlobe atlas *name*, once per process (downloaded the first time on a machine),
    from its kept facts when BrainGlobe's files are unchanged. ``ValueError`` when BrainGlobe
    cannot load it."""
    atlas_name = name.strip()
    root = cache_root()
    path = None if root is None else root / f"{_safe(atlas_name)}.json"
    facts, made = _kept_facts(path), None
    if facts is None:
        try:
            made = brainglobe_atlas(atlas_name)
        except Exception as exc:
            raise ValueError(f"Atlas '{atlas_name}' not found or failed to load: {exc}") from exc
        facts = facts_of(made, brainglobe_sources(made))
        if path is not None and facts.stamp is not None:
            try:
                with atomic_file(path, "w") as handle:
                    handle.write(facts.model_dump_json())
            except OSError as exc:
                logger.warning("atlas cache: could not save %s (%s)", path, exc)
    folder = None
    if root is not None and facts.version is not None:
        folder = root / _safe(f"{atlas_name}_v{facts.version}") / f"format{CACHE_FORMAT}"
    reader = _BrainGlobe(atlas_name, made, let_go=folder is not None)
    return BrainAtlas(facts, reader.volume, folder)


def get_position_range_mm(atlas: BrainAtlas, *, plane: Plane = "coronal") -> tuple[float, float]:
    """``(0, last)``: the first and last voxel planes along *plane*'s normal, atlas mm."""
    axis = slice_axis_index(atlas.space, plane)
    return 0.0, (atlas.shape[axis] - 1) * (atlas.resolution[axis] / 1000.0)


def brain_scale(atlas: BrainAtlas) -> float:
    """How many times the adult mouse brain's linear size *atlas*'s brain is (1.0 for CCFv3),
    from the annotated volume sampled every :data:`SAMPLE_UM`, to the nearest
    :data:`SCALE_STEP`."""

    def measure() -> np.ndarray:
        steps = [max(1, int(SAMPLE_UM // r)) for r in atlas.resolution]
        sampled = atlas.annotation[tuple(slice(None, None, k) for k in steps)]
        voxel_mm3 = float(np.prod(np.asarray(atlas.resolution) * np.asarray(steps) / 1000.0))
        return np.array([float(np.count_nonzero(sampled)) * voxel_mm3], dtype=np.float64)

    volume_mm3 = float(atlas.volume("brain_volume_mm3", measure)[0])
    if not math.isfinite(volume_mm3) or volume_mm3 <= 0:
        raise ValueError(f"An atlas brain volume must be positive, got {volume_mm3!r}")
    ratio = (volume_mm3 / REFERENCE_VOLUME_MM3) ** (1.0 / 3.0)
    return max(SCALE_STEP, round(round(ratio / SCALE_STEP) * SCALE_STEP, 2))


def _borrows_nissl(atlas: BrainAtlas) -> bool:
    extent = np.asarray(atlas.shape) * np.asarray(atlas.resolution) / 1000.0
    return (
        atlas.facts.coordinate_space in (None, *CCFV3_SPACES)
        and atlas.orientation == "asr"
        and atlas.atlas_name != AUGMENTED_ATLAS
        and bool(np.allclose(extent, CCFV3_EXTENT_MM, atol=0.026))
    )


def _real_images(atlas: BrainAtlas) -> tuple[str, ...]:
    borrowed = (BORROWED_NISSL,) if _borrows_nissl(atlas) else ()
    return (TEMPLATE, *atlas.facts.references, *borrowed)


def atlas_images(atlas: BrainAtlas) -> tuple[str, ...]:
    """``template``, the atlas's references, :data:`BORROWED_NISSL` where it takes the
    augmented atlas's Nissl, then the alias :data:`NISSL` (:func:`default_image`)."""
    return (*_real_images(atlas), NISSL)


def default_image(atlas: BrainAtlas) -> str:
    """The image :data:`NISSL` stands for: the borrowed Nissl, the augmented atlas's template,
    a reference named ``*nissl*``, else ``template``."""
    if _borrows_nissl(atlas):
        return BORROWED_NISSL
    if atlas.atlas_name == AUGMENTED_ATLAS:
        return TEMPLATE
    return next((name for name in _real_images(atlas) if "nissl" in name.lower()), TEMPLATE)


def resolve_image(atlas: BrainAtlas, name: str) -> str:
    """*name* as a real image of *atlas*; ``ValueError`` names the images it has."""
    if name == NISSL:
        return default_image(atlas)
    if name not in _real_images(atlas):
        raise ValueError(
            f"{atlas.atlas_name} has no image {name!r}; its images: "
            f"{', '.join(atlas_images(atlas))}"
        )
    return name


def atlas_volume(atlas: BrainAtlas, name: str) -> np.ndarray:
    """The atlas image *name* (one of :func:`atlas_images`) on the atlas grid."""
    name = resolve_image(atlas, name)
    if name != BORROWED_NISSL:
        return atlas.volume(name)

    def borrow() -> np.ndarray:
        source = load_atlas(AUGMENTED_ATLAS).template
        step = np.asarray(atlas.resolution) / 1000.0 / AUGMENTED_VOXEL_MM
        offset = 0.5 * step - 0.5 + np.array([AUGMENTED_AP_OFFSET_MM / AUGMENTED_VOXEL_MM, 0, 0])
        volume = np.empty(atlas.shape, dtype=source.dtype)
        shift: Callable[..., np.ndarray] = ndimage.affine_transform
        shift(
            source, np.diag(step), offset=offset, output_shape=atlas.shape, order=1, output=volume
        )
        volume[atlas.annotation == 0] = 0
        return volume

    return atlas.volume(BORROWED_NISSL, borrow)


def image_peak(atlas: BrainAtlas, name: str) -> float:
    """The brightest voxel of the atlas image *name*, kept in the atlas cache."""
    peak = atlas.volume(
        f"{name}_peak", lambda: np.array([np.max(atlas_volume(atlas, name), initial=0.0)])
    )
    return float(peak[0])
