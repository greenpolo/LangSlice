"""Atlas volumes ready to sample, and the two samplers that read them.

:mod:`langslice.core.atlas.planes` says where a plane's pixels lie in the
atlas volume (index coordinates); this module reads a volume there. One
definition of each volume, cached per atlas object: an image as contiguous
float32 (:func:`image_volume`), its cubic spline coefficients
(:func:`filtered_volume`, also kept on disk), and the annotation as dense
indices into its sorted ids (:func:`compact_annotation`, also kept on disk).

Two samplers read them with the same values: :func:`sample_points` on the CPU
(:func:`scipy.ndimage.map_coordinates`, a large request in bands on several
threads) and :func:`sample_points_on_device` with torch (a GPU, or the CPU for
a tensor that carries gradients). Both read zero outside the volume, and
nothing is interpolated across its edge. An image sampled with torch is
differentiable in its coordinates.
"""

from __future__ import annotations

import os
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, spline_filter1d

from langslice.core.atlas.disk_cache import cached_volume
from langslice.core.atlas.images import atlas_volume, image_token
from langslice.runtime.machine import gpu_scaled, io_threads, memory_scaled

ANNOTATION = "annotation"

_volume_cache: dict[tuple[Any, ...], np.ndarray] = {}
_filtered_cache: dict[tuple[Any, ...], np.ndarray] = {}
_peak_cache: dict[tuple[Any, ...], float] = {}
_annotation_index_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
_device_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
VOLUME_CACHE_BASE = 8
FILTERED_CACHE_BASE = 4
DEVICE_CACHE_BASE = 3
ANNOTATION_INDEX_CACHE_BASE = 2
_volume_lock = threading.RLock()
_filtered_lock = threading.RLock()
_annotation_lock = threading.RLock()
_device_lock = threading.RLock()


def atlas_key(
    cache: dict[Any, Any], lock: threading.RLock, atlas: Any, *parts: Any
) -> tuple[Any, ...]:
    """The key of *parts* for *atlas* in *cache*: a weak reference to the atlas
    object first, so the entry is the atlas's own (two atlases that share a name
    never meet; no ``id()`` is reused after one is freed) and is dropped from
    *cache* when the atlas is garbage collected, under *lock*, which is
    re-entrant because collection can run on a thread that already holds it."""
    holder: list[tuple[Any, ...]] = []

    def drop(_ref: Any) -> None:
        with lock:
            if holder:
                cache.pop(holder[0], None)

    key = (weakref.ref(atlas, drop), *parts)
    holder.append(key)
    return key


def image_volume(atlas: Any, kind: str) -> np.ndarray:
    """The atlas volume *kind* (``annotation`` or one of its images) as
    contiguous float32, cached per atlas in memory and on disk
    (:func:`langslice.core.atlas.disk_cache.cached_volume`): a 25 um mouse
    template is 300 MB as float32 and a fit samples it hundreds of times per
    section, and memory-mapped every process on the machine reads the same
    copy."""
    token = image_token(atlas, kind)
    key = atlas_key(_volume_cache, _volume_lock, atlas, kind, token)
    with _volume_lock:
        hit = _volume_cache.get(key)
        if hit is None:

            def build() -> np.ndarray:
                if kind == ANNOTATION:
                    return np.ascontiguousarray(atlas.annotation, dtype=np.float32)
                raw = atlas_volume(atlas, kind)
                return np.ascontiguousarray(raw, dtype=np.float32)

            hit = build() if token else cached_volume(atlas, f"{kind}_float32", build)
            _volume_cache[key] = hit
            while len(_volume_cache) > memory_scaled(VOLUME_CACHE_BASE):
                del _volume_cache[next(iter(_volume_cache))]
    return hit


def image_peak(atlas: Any, kind: str) -> float:
    """The brightest voxel of the atlas image *kind*, cached per atlas."""
    key = atlas_key(_peak_cache, _volume_lock, atlas, kind, image_token(atlas, kind))
    with _volume_lock:
        hit = _peak_cache.get(key)
        if hit is None:
            hit = _peak_cache[key] = float(np.max(image_volume(atlas, kind), initial=0.0))
    return hit


def filtered_volume(atlas: Any, kind: str, order: int) -> np.ndarray:
    """:func:`image_volume` pre-filtered for a spline of *order* > 1, cached
    in memory and on disk (:func:`langslice.core.atlas.disk_cache.cached_volume`).

    ``map_coordinates`` with ``order > 1`` spline-filters its whole input on
    every call (about 13 s for the 1024 x 512 x 512 rat template), so sampling
    one plane per section re-filtered the volume once per section. Filtering
    once and sampling with ``prefilter=False`` gives the same values.
    """
    token = image_token(atlas, kind)
    key = atlas_key(_filtered_cache, _filtered_lock, atlas, kind, int(order), token)
    with _filtered_lock:
        hit = _filtered_cache.get(key)
        if hit is None:

            def build() -> np.ndarray:
                return _spline_filter_threaded(image_volume(atlas, kind), order)

            hit = build() if token else cached_volume(atlas, f"{kind}_spline{int(order)}", build)
            _filtered_cache[key] = hit
            while len(_filtered_cache) > memory_scaled(FILTERED_CACHE_BASE):
                del _filtered_cache[next(iter(_filtered_cache))]
    return hit


def _spline_filter_threaded(vol: np.ndarray, order: int) -> np.ndarray:
    """``spline_filter(vol, order, mode="constant", output=float32)``, the same
    values, on several threads.

    The filter is separable: one 1-D pass along each axis in turn, every line
    independent of the others. Each pass is split into slabs across another
    axis, one per thread (scipy releases the GIL inside the pass): the 1024 x
    512 x 512 rat template filters in about 2.5 s instead of 12.
    """
    workers = io_threads()
    if workers == 1 or vol.ndim != 3:
        return spline_filter(vol, order=order, mode="constant", output=cast(Any, np.float32))
    out = np.array(vol, dtype=np.float32, copy=True)
    with ThreadPoolExecutor(workers) as pool:
        for axis in range(out.ndim):
            across = 1 if axis == 0 else 0
            bounds = np.linspace(0, out.shape[across], workers + 1).astype(int)

            def run(
                index: int, axis: int = axis, across: int = across, bounds: np.ndarray = bounds
            ) -> None:
                slab: list[slice] = [slice(None)] * out.ndim
                slab[across] = slice(int(bounds[index]), int(bounds[index + 1]))
                view = out[tuple(slab)]
                spline_filter1d(
                    view, order=order, axis=axis, mode="constant", output=cast(Any, view)
                )

            list(pool.map(run, range(workers)))
    return out


def compact_annotation(atlas: Any) -> tuple[np.ndarray, np.ndarray]:
    """(sorted ids, the annotation as indices into them), cached per atlas in
    memory and on disk (:func:`langslice.core.atlas.disk_cache.cached_volume`).
    The indices are 16-bit while the atlas has at most 65536 ids.

    Annotation ids are never sampled as float32: its 24-bit mantissa cannot
    hold the larger Allen structure ids (484682516 lands on 484682528).
    Sampling the dense indices makes every value round-trip exactly."""
    key = atlas_key(_annotation_index_cache, _annotation_lock, atlas)
    with _annotation_lock:
        hit = _annotation_index_cache.get(key)
        if hit is not None:
            return hit
        ids = cached_volume(
            atlas, "annotation_ids", lambda: np.unique(np.asarray(atlas.annotation))
        )

        def dense() -> np.ndarray:
            dtype = np.uint16 if len(ids) <= np.iinfo(np.uint16).max + 1 else np.uint32
            lookup = np.zeros(int(ids.max()) + 1, dtype=dtype)
            lookup[ids] = np.arange(len(ids), dtype=dtype)
            return lookup[np.asarray(atlas.annotation)]

        index = cached_volume(atlas, "annotation_index", dense)
        hit = (np.asarray(ids), index)
        _annotation_index_cache[key] = hit
        while len(_annotation_index_cache) > memory_scaled(ANNOTATION_INDEX_CACHE_BASE):
            del _annotation_index_cache[next(iter(_annotation_index_cache))]
        return hit


SAMPLE_SPLIT_PIXELS = 1 << 17
_sample_pools: dict[int, ThreadPoolExecutor] = {}


def _sample_pool() -> ThreadPoolExecutor:
    """This process's sampling threads (a forked child makes its own: a
    parent's pool has no threads there)."""
    pid = os.getpid()
    pool = _sample_pools.get(pid)
    if pool is None:
        _sample_pools.clear()
        pool = _sample_pools.setdefault(
            pid, ThreadPoolExecutor(io_threads(), thread_name_prefix="atlas-sample")
        )
    return pool


def sample_points(
    vol: np.ndarray, coords: np.ndarray, *, order: int, prefilter: bool
) -> np.ndarray:
    """*vol* at index coordinates *coords* (``(3, ...)``, the volume's axis
    order): ``map_coordinates(vol, coords, order=order, mode="constant",
    cval=0.0, prefilter=prefilter)``, the same values, a large request in bands
    along its first axis on several threads (each point is sampled on its own;
    scipy releases the GIL while it samples). The result has *vol*'s sample
    type."""

    def band(rows: slice) -> np.ndarray:
        return map_coordinates(
            vol, coords[:, rows], order=order, mode="constant", cval=0.0, prefilter=prefilter
        )

    if coords.ndim < 2:
        raise ValueError("coords is (3, ...) index coordinates")
    height = coords.shape[1]
    if (prefilter and order > 1) or coords[0].size < SAMPLE_SPLIT_PIXELS or height < 2:
        return band(slice(None))
    bounds = np.linspace(0, height, min(io_threads(), height) + 1).astype(int)
    bands = [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    return np.concatenate(list(_sample_pool().map(band, bands)), axis=0)


def nearest_index(coords: Any) -> Any:
    """The voxel each index coordinate of *coords* reads by nearest
    neighbour, as scipy's order-0 sampling picks it (``floor(c + 0.5)``); a
    numpy array or a torch tensor, returned as the same."""
    if isinstance(coords, np.ndarray):
        return np.floor(coords + 0.5).astype(np.int64)
    import torch

    return torch.floor(coords + 0.5).to(torch.int64)


def device_volume(atlas: Any, kind: str, device: str) -> Any:
    """The atlas volume *kind* as a torch tensor on *device*, cached per atlas
    (at most :data:`DEVICE_CACHE_BASE` times the GPU's memory steps,
    :func:`~langslice.runtime.machine.gpu_scaled`, the least recently used
    dropped): an
    image as float32, ``annotation`` as its dense indices
    (:func:`compact_annotation`), 16-bit while they fit."""
    import torch

    key = atlas_key(
        cast("dict[Any, Any]", _device_cache),
        _device_lock,
        atlas,
        kind,
        str(device),
        image_token(atlas, kind),
    )
    with _device_lock:
        hit = _device_cache.get(key)
        if hit is not None:
            _device_cache.move_to_end(key)
            return hit
        if kind == ANNOTATION:
            index = np.asarray(compact_annotation(atlas)[1])
            signed = np.int16 if index.dtype == np.uint16 else np.int32
            hit = torch.from_numpy(np.ascontiguousarray(index).view(signed).copy()).to(device)
        else:
            hit = torch.from_numpy(np.array(image_volume(atlas, kind))).to(device)
        _device_cache[key] = hit
        while len(_device_cache) > gpu_scaled(DEVICE_CACHE_BASE):
            _device_cache.popitem(last=False)
    return hit


def unsigned_index(values: Any) -> Any:
    """Dense annotation indices read from :func:`device_volume` as whole
    numbers from 0: the 16-bit ones are stored signed (torch has no unsigned
    16-bit indexing), so they are widened and their sign bit put back."""
    import torch

    wide = values.to(torch.int64)
    return wide & 0xFFFF if values.dtype == torch.int16 else wide


def corner_weights(coords: Any) -> list[tuple[tuple[Any, Any, Any], Any]]:
    """The eight voxels around each index coordinate of *coords* (``(3,
    ...)``, a numpy array or a torch tensor) and the weight linear
    interpolation gives each: ``[((i, j, k), weight), ...]``. A torch weight
    is differentiable in *coords*."""
    base = nearest_index(coords - 0.5)
    along = [coords[axis] - base[axis] for axis in range(3)]
    corners: list[tuple[tuple[Any, Any, Any], Any]] = []
    for step_0 in (0, 1):
        for step_1 in (0, 1):
            for step_2 in (0, 1):
                steps = (step_0, step_1, step_2)
                weight = 1.0
                for axis, step in enumerate(steps):
                    weight = weight * (along[axis] if step else 1.0 - along[axis])
                corners.append(((base[0] + step_0, base[1] + step_1, base[2] + step_2), weight))
    return corners


def inside_volume(shape: Any, coords: Any) -> Any:
    """Which index coordinates of *coords* (``(3, ...)`` or three arrays, numpy
    or torch) lie inside a volume of *shape*, edges included: where scipy's
    constant mode samples it and not the zero outside."""
    inside = (coords[0] >= 0) & (coords[0] <= shape[0] - 1)
    for axis in (1, 2):
        inside = inside & (coords[axis] >= 0) & (coords[axis] <= shape[axis] - 1)
    return inside


def gather_voxels(volume: Any, index: Any) -> Any:
    """The voxels of *volume* (a 3-D numpy array or torch tensor) at
    whole-number *index* (three arrays of one shape), zero outside it."""
    shape = volume.shape
    inside = inside_volume(shape, index)
    if isinstance(volume, np.ndarray):
        held = [np.clip(index[axis], 0, shape[axis] - 1) for axis in range(3)]
        return np.where(inside, volume[held[0], held[1], held[2]], 0)
    import torch

    flat = (
        index[0].clamp(0, shape[0] - 1) * (shape[1] * shape[2])
        + index[1].clamp(0, shape[1] - 1) * shape[2]
        + index[2].clamp(0, shape[2] - 1)
    )
    values = volume.reshape(-1)[flat.reshape(-1)].reshape(flat.shape)
    return torch.where(inside, values, torch.zeros((), dtype=values.dtype, device=values.device))


def nearest_voxels(volume: Any, coords: Any) -> Any:
    """The voxel of *volume* (a 3-D torch tensor) nearest each index
    coordinate of *coords* (``(3, ...)`` tensor), zero for a coordinate
    outside the volume: scipy's constant mode reads its constant from the
    first step past an edge, before the nearest voxel changes."""
    import torch

    values = gather_voxels(volume, nearest_index(coords))
    return torch.where(inside_volume(volume.shape, coords), values, torch.zeros_like(values))


def sample_points_on_device(volume: Any, coords: Any, *, order: int) -> Any:
    """*volume* (a 3-D torch tensor) at index coordinates *coords* (``(3,
    ...)`` tensor on its device), the values :func:`sample_points` reads:
    *order* 0 the nearest voxel, 1 linear between the eight around the point
    and differentiable in *coords*; zero outside the volume. The volume is
    read as it is stored: nothing of its size is copied."""
    import torch

    if order == 0:
        return nearest_voxels(volume, coords)
    if order != 1:
        raise ValueError("torch sampling is nearest (order 0) or linear (order 1)")
    total = torch.zeros(coords.shape[1:], dtype=coords.dtype, device=coords.device)
    for index, weight in corner_weights(coords):
        total = total + weight * gather_voxels(volume, index).to(coords.dtype)
    return torch.where(inside_volume(volume.shape, coords), total, torch.zeros_like(total))
