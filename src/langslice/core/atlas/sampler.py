"""The atlas as a differentiable function of 3-D points: ``job.atlas.sampler()``.

:class:`AtlasSampler` holds the atlas's volumes on one torch device and reads
them at any tensor of points in atlas micrometres (trilinear, through
``grid_sample``), so a loss on what it reads sends its gradient back to the
points and to whatever placed them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from langslice.core.atlas.disk_cache import cached_volume
from langslice.core.atlas.regions import RegionSet
from langslice.core.atlas.sampling import compact_annotation
from langslice.core.refusal import RefusalCode, RefusedError


@dataclass(frozen=True)
class _Sampling:
    """How volumes are read: ``percentile`` scales images, ``clip_mm`` caps region distance.

    A volume goes to the device in slabs of whole planes, about ``slab_voxels`` voxels each,
    and is averaged there slab by slab: the device never holds a second whole volume beside
    the ones the sampler keeps, and the computer's memory no float copy of one.
    """

    percentile: float = 99.0
    clip_mm: float = 2.0
    slab_voxels: int = 1 << 23


SAMPLING = _Sampling()


@dataclass
class AtlasSample:
    """What :class:`AtlasSampler` read at a tensor of points: every channel shaped
    like the points without their last axis.
    """

    images: dict[str, torch.Tensor]
    inside: torch.Tensor
    distances: dict[str, torch.Tensor] = field(default_factory=dict[str, torch.Tensor])
    classes: torch.Tensor | None = None

    def __getitem__(self, image: str) -> torch.Tensor:
        """The atlas image *image* at the points."""
        return self.images[image]

    def distance(self, region: str) -> torch.Tensor:
        """Millimetres from each point to region *region* (0 inside it)."""
        if region not in self.distances:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"the sampler measures no distance to {region!r}; it has "
                f"{', '.join(self.distances) or 'none'}: name it in regions=",
            )
        return self.distances[region]


class AtlasSampler:
    """The atlas's volumes on *device*, read at points in atlas micrometres
    (``job.atlas.sampler(...)`` makes one).

    Parameters
    ----------
    images
        The atlas images to read (``template``, ``nissl``, ...).
    regions
        Region names (as ``job.atlas.regions`` takes them) to measure distances
        to.
    classes
        A region set whose entries are the classes ``sample.classes`` reads;
        None reads none.
    um
        Read the volumes averaged to about this many micrometres per voxel (a
        whole number of the atlas's own); None keeps the atlas's.
    find_regions
        Region name to the atlas's ids of it and its descendants.
    read_image
        Image name to its volume on the atlas grid.
    exclude
        Atlas region ids read as outside the brain: ``inside`` 0 and every
        image 0 there.
    """

    def __init__(
        self,
        atlas: Any,
        *,
        images: Sequence[str],
        regions: Sequence[str],
        device: Any,
        um: float | None,
        find_regions: Any,
        read_image: Any,
        classes: RegionSet | None = None,
        exclude: Iterable[int] = (),
    ) -> None:
        self.device = torch.device(device)
        self.resolution_um = tuple(float(r) for r in atlas.resolution)
        self.factor = 1 if um is None else max(1, round(float(um) / max(self.resolution_um)))
        self.clip_mm = SAMPLING.clip_mm
        ids, indices = compact_annotation(atlas)
        self._ids = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=self.device)
        self._annotation = np.asarray(indices)
        self._indices: torch.Tensor | None = None
        inside = self._annotation != _background_index(ids)
        excluded = np.asarray(list(exclude), dtype=np.int64)
        kept = None
        if excluded.size:
            kept = ~np.isin(np.asarray(ids, dtype=np.int64), excluded)[self._annotation]
            inside &= kept
        self.image_names = tuple(images)
        self.class_names = () if classes is None else tuple(classes.names)
        self.region_names = tuple(regions)
        self.shape = tuple(int(n) // self.factor for n in self._annotation.shape)
        first_class = len(self.image_names) + 1
        self._volumes = self._empty(first_class + (0 if classes is None else len(classes.entries)))
        for at, name in enumerate(self.image_names):
            self._fill(self._volumes[0, at], _scaled(read_image(name), inside, kept))
        self._fill(self._volumes[0, first_class - 1], _as_float(inside), smooth=True)
        if classes is not None:
            self._fill_classes(self._volumes[0, first_class:], classes, ids)
        self._distances = self._empty(len(self.region_names)) if self.region_names else None
        if self._distances is not None:
            for at, name in enumerate(self.region_names):
                distance = self._distance(atlas, name, find_regions(name), indices, ids)
                self._fill(self._distances[0, at], _as_float(distance))
        self.to_grid = self._to_grid()

    def _empty(self, channels: int) -> torch.Tensor:
        """``(1, channels, D, H, W)`` on the device, for :meth:`_fill` to write each channel."""
        return torch.empty((1, channels, *self.shape), dtype=torch.float32, device=self.device)

    def _plane_runs(self) -> list[tuple[int, int]]:
        """The sampler's planes in runs ``(low, high)``, each made from about
        :data:`SAMPLING` ``slab_voxels`` voxels of the atlas grid.
        """
        _depth, height, width = self._annotation.shape
        return _runs(self.shape[0], SAMPLING.slab_voxels // (height * width * self.factor))

    def _averaged(self, slab: torch.Tensor) -> torch.Tensor:
        """*slab*, whole planes of the atlas grid on the device, averaged by :attr:`factor`."""
        f = self.factor
        return slab if f == 1 else F.avg_pool3d(slab[None, None], f, f)[0, 0]

    def _fill(
        self,
        held: torch.Tensor,
        planes: Callable[[int, int], np.ndarray],
        *,
        smooth: bool = False,
    ) -> None:
        """Write a volume averaged by :attr:`factor` into *held* ``(D, H, W)``: *planes*
        gives its planes ``low`` to ``high`` on the atlas grid as float32. *smooth* then
        averages over each voxel's 3x3x3 neighbourhood (the outline's slope): a run is made
        with a plane more on each side, so every voxel gets the whole volume's average.
        """
        f, depth, halo = self.factor, self.shape[0], 1 if smooth else 0
        for low, high in self._plane_runs():
            first, last = max(low - halo, 0), min(high + halo, depth)
            slab = self._averaged(torch.from_numpy(planes(first * f, last * f)).to(self.device))
            if smooth:
                slab = F.avg_pool3d(slab[None, None], 3, 1, 1, count_include_pad=False)[0, 0]
            held[low:high] = slab[low - first : high - first]

    def _fill_classes(self, held: torch.Tensor, classes: RegionSet, ids: Any) -> None:
        """Write into *held* ``(K, D, H, W)`` each class's share of every coarsened voxel."""
        f = self.factor
        class_of_index = np.asarray(
            classes.member_of(np.asarray(ids, dtype=np.int64)), dtype=np.int16
        )
        for low, high in self._plane_runs():
            members = class_of_index[self._annotation[low * f : high * f]]
            labelled = torch.from_numpy(members).to(self.device)
            for k in range(int(held.shape[0])):
                held[k, low:high] = self._averaged((labelled == k + 1).to(torch.float32))

    def __repr__(self) -> str:
        return (
            f"AtlasSampler({', '.join(self.image_names) or 'no images'}; regions "
            f"{', '.join(self.region_names) or 'none'}; {self.shape} voxels of "
            f"{self.factor} atlas voxels on {self.device})"
        )

    def _distance(
        self, atlas: Any, name: str, region_ids: Iterable[int], indices: np.ndarray, ids: Any
    ) -> np.ndarray:
        """Millimetres to region *name* on the atlas grid, from the disk cache."""
        from scipy import ndimage

        wanted = np.isin(np.asarray(ids), np.asarray(list(region_ids)))
        if not wanted.any():
            raise RefusedError(
                RefusalCode.NOT_FOUND, f"region {name!r} has no voxels in this atlas"
            )
        resolution_mm = np.asarray(self.resolution_um) / 1000.0

        def build() -> np.ndarray:
            outside = ~wanted[np.asarray(indices)]
            distance = ndimage.distance_transform_edt(outside, sampling=resolution_mm)
            return np.minimum(np.asarray(distance), self.clip_mm).astype(np.float32)

        key = "distance_" + "_".join(str(int(i)) for i in np.flatnonzero(wanted)[:8])
        return np.asarray(cached_volume(atlas, f"{key}_{int(wanted.sum())}", build))

    def _to_grid(self) -> torch.Tensor:
        """``(3, 4)``: atlas micrometres ``[a0, a1, a2, 1]`` to ``grid_sample`` coordinates."""
        resolution = np.asarray(self.resolution_um, dtype=np.float64)
        size = np.asarray(self.shape, dtype=np.float64)
        span = 2.0 / (self.factor * (size - 1.0))
        scale = span / resolution
        shift = -span * (self.factor - 1) / 2.0 - 1.0
        affine = np.zeros((3, 4))
        affine[[0, 1, 2], [0, 1, 2]] = scale
        affine[:, 3] = shift
        return torch.as_tensor(affine[::-1].copy(), dtype=torch.float32, device=self.device)

    def _grid(self, points_um: torch.Tensor) -> torch.Tensor:
        """*points_um* ``(..., 3)`` as normalized ``grid_sample`` coordinates on these volumes."""
        to_grid = self.to_grid.to(points_um.dtype)
        return points_um.to(self.device) @ to_grid[:, :3].T + to_grid[:, 3]

    def __call__(self, points_um: torch.Tensor) -> AtlasSample:
        """Read the atlas at *points_um* (``(..., 3)``, atlas micrometres)."""
        return self.at_grid(self._grid(points_um))

    def image_at_grid(self, grid: torch.Tensor, name: str) -> torch.Tensor:
        """Read one atlas image *name* at *grid* ``(..., 3)`` without sampling other channels."""
        try:
            index = self.image_names.index(name)
        except ValueError:
            raise KeyError(name) from None
        shape = grid.shape[:-1]
        flat = grid.reshape(1, -1, 1, 1, 3)
        return F.grid_sample(
            self._volumes[:, index : index + 1],
            flat,
            mode="bilinear",
            align_corners=True,
            padding_mode="zeros",
        ).reshape(shape)

    def at_grid(self, grid: torch.Tensor) -> AtlasSample:
        """Read the atlas at *grid* (``(..., 3)``): points already mapped by
        :attr:`to_grid`, so a caller that moves many points by one affine folds
        that map into its own and reads with no per-point step.
        """
        shape = grid.shape[:-1]
        flat = grid.reshape(1, -1, 1, 1, 3)
        read = F.grid_sample(
            self._volumes, flat, mode="bilinear", align_corners=True, padding_mode="zeros"
        ).reshape(self._volumes.shape[1], *shape)
        count = len(self.image_names)
        images = {name: read[i] for i, name in enumerate(self.image_names)}
        inside = read[count]
        classes = read[count + 1 :].movedim(0, -1) if self.class_names else None
        distances: dict[str, torch.Tensor] = {}
        if self._distances is not None:
            far = F.grid_sample(
                self._distances, flat, align_corners=True, padding_mode="border"
            ).reshape(len(self.region_names), *shape)
            distances = {name: far[i] for i, name in enumerate(self.region_names)}
        return AtlasSample(images, inside, distances, classes)

    def _nearest_indices(self) -> torch.Tensor:
        """``(1, 1, D, H, W)`` on the device: the annotation's index at the middle atlas voxel
        of each coarse voxel, as float32 for ``grid_sample``.
        """
        f = self.factor
        picked = self._annotation[f // 2 :: f, f // 2 :: f, f // 2 :: f]
        held = torch.empty(picked.shape, dtype=torch.float32, device=self.device)
        planes = SAMPLING.slab_voxels // (picked.shape[1] * picked.shape[2])
        for low, high in _runs(picked.shape[0], planes):
            slab = picked[low:high].astype(np.float32)
            held[low:high] = torch.from_numpy(slab).to(self.device)
        return held[None, None]

    def labels(self, points_um: torch.Tensor) -> torch.Tensor:
        """The atlas region id at each point (nearest voxel; 0 outside). The
        first call puts the annotation on the device; a sampler never asked for
        labels holds no copy of it there.
        """
        with torch.no_grad():
            if self._indices is None:
                self._indices = self._nearest_indices()
            grid = self._grid(points_um).reshape(1, -1, 1, 1, 3)
            index = F.grid_sample(
                self._indices, grid, mode="nearest", align_corners=True, padding_mode="zeros"
            ).reshape(points_um.shape[:-1])
            return self._ids[index.round().long().clamp(0, len(self._ids) - 1)]


def _runs(depth: int, planes: int) -> list[tuple[int, int]]:
    """*depth* planes as runs ``(low, high)`` of *planes* each, none shorter than 2 while
    *depth* allows: with a neighbouring plane on one side a run is then 3 planes deep, the
    least ``avg_pool3d`` takes for a kernel of 3.
    """
    lows = list(range(0, depth, max(2, planes)))
    if len(lows) > 1 and depth - lows[-1] < 2:
        lows.pop()
    return list(zip(lows, [*lows[1:], depth], strict=False))


def _as_float(volume: np.ndarray) -> Callable[[int, int], np.ndarray]:
    """*volume*'s planes ``low`` to ``high`` as a float32 array of their own."""
    return lambda low, high: np.array(volume[low:high], dtype=np.float32)


def _scaled(
    volume: np.ndarray, inside: np.ndarray, kept: np.ndarray | None
) -> Callable[[int, int], np.ndarray]:
    """The image *volume*'s planes ``low`` to ``high`` as float32, 0 where *kept* is False,
    over the image's :func:`_scale` inside the brain.
    """
    scale = _scale(volume, inside)

    def planes(low: int, high: int) -> np.ndarray:
        part = np.array(volume[low:high], dtype=np.float32)
        if kept is not None:
            part = part * kept[low:high]
        return part / scale

    return planes


def _background_index(ids: Any) -> int:
    """The compact index of region id 0 (outside the brain)."""
    found = np.flatnonzero(np.asarray(ids) == 0)
    return int(found[0]) if found.size else -1


def _scale(volume: np.ndarray, inside: np.ndarray) -> float:
    """The image's :data:`SAMPLING` ``percentile`` over the voxels *inside* marks (1 when empty)."""
    values = volume[inside]
    if values.size == 0:
        return 1.0
    step = max(1, values.size // 1_000_000)
    top = float(np.percentile(np.asarray(values[::step], dtype=np.float32), SAMPLING.percentile))
    return top if top > 0 else 1.0
