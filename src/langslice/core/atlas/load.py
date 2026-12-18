"""Loading a BrainGlobe atlas once per process, and its voxel planes along a slicing axis."""

from __future__ import annotations

import contextlib
import os
import sys
import time
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from langslice.core.atlas.held import HeldAtlas, Source, facts_of, remember, remembered
from langslice.core.space import (
    Plane,
    atlas_space_context,
    shown_transposed,
    slice_axis_index,
)

DEFAULT_ATLAS_NAME = "allen_mouse_25um"


class _AtlasLike(Protocol):
    atlas_name: str
    orientation: str
    template: np.ndarray
    annotation: np.ndarray
    resolution: Sequence[float]
    metadata: dict[str, object]


def canonicalize_atlas_name(name: str) -> str:
    """An atlas identifier stripped; empty is :data:`DEFAULT_ATLAS_NAME`."""
    return name.strip() or DEFAULT_ATLAS_NAME


@lru_cache(maxsize=64)
def load_atlas(name: str) -> HeldAtlas:
    """Load and cache a BrainGlobe atlas; the first call downloads if needed.

    The atlas comes as LangSlice holds it (:class:`~langslice.core.atlas.held.HeldAtlas`). Within
    :data:`LATEST_CHECK_S` of BrainGlobe's check for a newer version (or with that check
    skipped) it is read from the facts kept in the atlas cache, without importing
    ``brainglobe_atlasapi``; else BrainGlobe loads it and its facts are kept for the next process.
    """
    atlas_name = canonicalize_atlas_name(name)
    skip_latest = os.environ.get("LANGSLICE_ATLAS_SKIP_LATEST_CHECK") not in (None, "", "0")
    checked_lately = not skip_latest and _checked_lately(atlas_name)
    if skip_latest or checked_lately:
        kept = remembered(atlas_name)
        if kept is not None:
            return HeldAtlas(
                kept, lambda: _brainglobe(atlas_name, check_latest=False), whole_volume
            )
    try:
        if skip_latest:
            _require_local(atlas_name)
        atlas = _brainglobe(atlas_name, check_latest=not (skip_latest or checked_lately))
    except Exception as exc:
        raise ValueError(f"Atlas '{atlas_name}' not found or failed to load: {exc}") from exc
    if not skip_latest and not checked_lately:
        _mark_checked(atlas_name)
    facts = facts_of(atlas)
    source = _source(atlas)
    if source is not None:
        remember(facts, source)
    return HeldAtlas(
        facts, lambda: _brainglobe(atlas_name, check_latest=False), whole_volume, made=atlas
    )


def _require_local(atlas_name: str) -> None:
    """``FileNotFoundError`` when BrainGlobe's folder holds no copy of *atlas_name*."""
    from brainglobe_atlasapi import config as bg_config

    bg_dir = bg_config.get_brainglobe_dir()
    if not (
        list(bg_dir.glob(f"{atlas_name}_v*"))
        or list(bg_dir.glob(f"brainglobe-atlasapi/atlases/{atlas_name}/*/manifest.json"))
    ):
        raise FileNotFoundError(
            f"atlas not present in local cache {bg_dir} (offline mode; GIN download skipped)"
        )


def _brainglobe(atlas_name: str, *, check_latest: bool) -> Any:
    """BrainGlobe's own object of *atlas_name* (:func:`shared_loader`), made by one process at a
    time; *check_latest* lets BrainGlobe ask the network for a newer version."""
    loader = shared_loader()
    with contextlib.redirect_stdout(sys.stderr), atlas_lock(atlas_name):
        return loader(atlas_name) if check_latest else loader(atlas_name, check_latest=False)


def _source(atlas: Any) -> Source | None:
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


SHARED_VOLUMES = ("template", "annotation", "hemispheres")
ATLAS_LOCK_TIMEOUT_S = 3600.0


@contextlib.contextmanager
def atlas_lock(atlas_name: str) -> Iterator[None]:
    """Hold the machine-wide lock of *atlas_name*: one process reads from BrainGlobe at a time."""
    from filelock import FileLock

    folder = Path.home() / ".cache" / "langslice" / "atlas-locks"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / f"{atlas_name}.lock"), timeout=ATLAS_LOCK_TIMEOUT_S):
        yield


def whole_volume(atlas: Any, name: str) -> np.ndarray:
    """The whole volume *name* (one of :data:`SHARED_VOLUMES`) of *atlas*, BrainGlobe's own
    object, as BrainGlobe reads it, one process at a time."""
    from brainglobe_atlasapi import BrainGlobeAtlas as BrainGlobeLoader

    with atlas_lock(str(getattr(atlas, "atlas_name", "atlas"))):
        return np.asarray(getattr(BrainGlobeLoader, name).fget(atlas))


@lru_cache(maxsize=1)
def shared_loader() -> type:
    """BrainGlobe's atlas class reading its whole volumes memory-mapped from the disk cache."""
    from brainglobe_atlasapi import BrainGlobeAtlas as BrainGlobeLoader

    from langslice.core.atlas.disk_cache import cached_volume

    def shared(name: str) -> property:
        def read(atlas: object) -> np.ndarray:
            return cached_volume(atlas, name, lambda: whole_volume(atlas, name))

        return property(read, doc=getattr(BrainGlobeLoader, name).__doc__)

    return type(
        "SharedVolumesAtlas",
        (BrainGlobeLoader,),
        {name: shared(name) for name in SHARED_VOLUMES},
    )


LATEST_CHECK_S = 24 * 3600.0
"""How long BrainGlobe's check for a newer atlas version holds: a process
that opens the atlas within it reads the local copy without asking the
network, so a script starts without a round trip and works offline."""


def _check_mark(atlas_name: str) -> Path | None:
    from langslice.core.atlas.disk_cache import cache_root

    root = cache_root()
    return None if root is None else root / "latest-checked" / atlas_name


def _checked_lately(atlas_name: str) -> bool:
    """Whether BrainGlobe checked this atlas for a newer version lately and a local copy exists."""
    mark = _check_mark(atlas_name)
    try:
        return mark is not None and time.time() - mark.stat().st_mtime < LATEST_CHECK_S
    except OSError:
        return False


def _mark_checked(atlas_name: str) -> None:
    mark = _check_mark(atlas_name)
    if mark is None:
        return
    with contextlib.suppress(OSError):
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()


def _resolution_mm_for_plane(atlas: _AtlasLike, plane: Plane) -> float:
    context = atlas_space_context(atlas)
    axis = slice_axis_index(context, plane)
    return context.resolution_um[axis] / 1000.0


def _n_slices_for_plane(atlas: _AtlasLike, plane: Plane) -> int:
    context = atlas_space_context(atlas)
    axis = slice_axis_index(context, plane)
    return context.shape[axis]


VOXEL_PLANE_TOLERANCE = 1e-6
"""When a plane is read straight off the voxel grid, in voxels.

The plane a position names is ``position_mm / resolution`` along the
normal axis, continuous, whatever the cutting angles
(:func:`plane_normal_index`). A plane with both angles exactly zero whose
index is within this tolerance of a whole number lies on a voxel
plane, and its pixels are that voxel plane's, read with
:func:`numpy.take`; every other plane is sampled
(:mod:`langslice.core.atlas.planes`: an image interpolated, the
annotation by nearest label). The tolerance only absorbs floating point
(``0.15 / 0.05`` is not exactly 3): a millionth of a voxel moves an
interpolated image by about a millionth of the difference between two
neighbouring voxel planes, below what a float32 holds, so the exact read
and the sampled one meet without a step.
"""


def plane_normal_index(
    atlas: _AtlasLike,
    position_mm: float,
    plane: Plane = "coronal",
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> float:
    """The continuous index along the slice-normal axis of the plane *position_mm*
    names, the same at every cutting angle.

    ``ValueError`` for a flat plane (both angles zero) whose nearest voxel
    plane is outside the volume. A tilted plane is not checked: where it leaves
    the volume it reads zero.
    """
    index = position_mm / _resolution_mm_for_plane(atlas, plane)
    if pitch_deg or yaw_deg:
        return index
    n_slices = _n_slices_for_plane(atlas, plane)
    nearest = int(round(index))
    if nearest < 0 or nearest >= n_slices:
        _, max_pos = get_position_range_mm(atlas, plane=plane)
        raise ValueError(
            f"Position {position_mm:.3f}mm (plane={plane}) maps to index {nearest}, "
            f"out of range [0, {n_slices - 1}]. "
            f"Valid range for '{atlas.atlas_name}': 0.0mm to {max_pos:.3f}mm"
        )
    return index


def voxel_plane_index(
    atlas: _AtlasLike,
    position_mm: float,
    plane: Plane = "coronal",
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> int | None:
    """The voxel plane the plane at *position_mm* lies on, or None when it lies on
    none and is sampled (:data:`VOXEL_PLANE_TOLERANCE`). ``ValueError`` as
    :func:`plane_normal_index`.
    """
    index = plane_normal_index(atlas, position_mm, plane, pitch_deg, yaw_deg)
    if pitch_deg or yaw_deg:
        return None
    nearest = int(round(index))
    return nearest if abs(index - nearest) <= VOXEL_PLANE_TOLERANCE else None


def voxel_plane(volume: np.ndarray, atlas: _AtlasLike, index: int, plane: Plane) -> np.ndarray:
    """Voxel plane *index* of *volume* (on the atlas's grid) along *plane*'s
    normal axis, oriented for display."""
    axis = slice_axis_index(atlas_space_context(atlas), plane)
    return orient_slice_for_display(np.asarray(np.take(volume, index, axis=axis)), plane)


def get_position_range_mm(atlas: _AtlasLike, *, plane: Plane = "coronal") -> tuple[float, float]:
    """Return (min_mm, max_mm) along the given slicing plane's normal axis."""
    res_mm = _resolution_mm_for_plane(atlas, plane)
    n_slices = _n_slices_for_plane(atlas, plane)
    return 0.0, (n_slices - 1) * res_mm


def orient_slice_for_display(slice_2d: np.ndarray, plane: Plane) -> np.ndarray:
    """Orient atlas slices for visual comparison with histology images."""
    if shown_transposed(plane):
        return np.swapaxes(slice_2d, 0, 1)
    return slice_2d
