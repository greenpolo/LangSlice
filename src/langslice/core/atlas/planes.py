"""Atlas planes: where a cut lies in a BrainGlobe atlas, and what the atlas
holds there."""

from __future__ import annotations

import functools
import threading
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.spatial.transform import Rotation

from langslice.core.atlas.images import resolve_image
from langslice.core.atlas.load import (
    plane_normal_index,
    voxel_plane,
    voxel_plane_index,
)
from langslice.core.atlas.sampling import (
    ANNOTATION,
    atlas_key,
    compact_annotation,
    corner_weights,
    filtered_volume,
    gather_voxels,
    image_volume,
    inside_volume,
    sample_points,
)
from langslice.core.space import (
    AtlasSpaceContext,
    Plane,
    atlas_space_context,
    shown_transposed,
    slice_axis_index,
)
from langslice.runtime.machine import memory_scaled

if TYPE_CHECKING:
    from langslice.core.atlas.regions import RegionSet

PixelOrder = Literal["xy", "row_col"]
LEFT = "left"
RIGHT = "right"
HEMISPHERES: tuple[str, str] = (LEFT, RIGHT)
ANNOTATION_PLANE_CACHE_BASE = 256
_annotation_plane_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_annotation_plane_lock = threading.RLock()


def plane_axes(atlas: Any, plane: Plane = "coronal") -> tuple[int, int, int]:
    """``(normal_axis, row_axis, col_axis)`` of *plane* in atlas array order.

    Row and col are the two non-normal axes in ascending index order, the
    layout :func:`numpy.take` produces.
    """
    context = atlas_space_context(atlas)
    normal = slice_axis_index(context, plane)
    row, col = (a for a in range(3) if a != normal)
    return normal, row, col


def build_rotation_matrix(
    pitch_deg: float, yaw_deg: float, *, row_axis: int, col_axis: int
) -> np.ndarray:
    """3x3 rotation: *pitch_deg* about *col_axis*, then *yaw_deg* about
    *row_axis*.

    Extrinsic composition, ``R_yaw @ R_pitch``, about atlas array axes (not
    anatomical names).
    """
    letters = "".join("xyz"[axis] for axis in (col_axis, row_axis))
    return np.asarray(
        Rotation.from_euler(letters, [pitch_deg, yaw_deg], degrees=True).as_matrix(),
        dtype=np.float64,
    )


@dataclass(frozen=True)
class SlicePlane:
    """One plane through the atlas as a section is cut: *position_mm* along
    the job's slicing axis (the stack's convention) and the cutting angles
    *pitch_deg* and *yaw_deg*."""

    position_mm: float
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0

    def on(self, atlas: Any, plane: Plane) -> AtlasPlanes:
        """This plane through *atlas* cut along *plane* (:class:`AtlasPlanes`)."""
        return AtlasPlanes.at(atlas, plane, self.position_mm, self.pitch_deg, self.yaw_deg)

    @property
    def angles(self) -> tuple[float, float]:
        """``(pitch_deg, yaw_deg)``."""
        return float(self.pitch_deg), float(self.yaw_deg)


@dataclass(frozen=True)
class _Basis:
    """One plane in volume index coordinates; ``on_voxel_plane`` is the voxel plane it lies on."""

    centre: np.ndarray
    step_row: np.ndarray
    step_col: np.ndarray
    on_voxel_plane: int | None


@dataclass(frozen=True, eq=False)
class AtlasPlanes:
    """Planes through an atlas at placements: one, or many at once.

    Make them with :meth:`at`. ``position_mm``, ``pitch_deg`` and ``yaw_deg``
    are arrays of one shape, the planes' :attr:`batch_shape` (``()`` for one
    plane); every result leads with that shape.

    Attributes
    ----------
    plane
        ``coronal``, ``sagittal`` or ``horizontal``.
    position_mm
        Atlas millimetres along the slicing axis, where each plane crosses the
        volume's in-plane centre.
    pitch_deg, yaw_deg
        The cutting angles, in the module's convention.
    """

    atlas: Any
    plane: Plane
    position_mm: np.ndarray
    pitch_deg: np.ndarray
    yaw_deg: np.ndarray

    @classmethod
    def at(
        cls,
        atlas: Any,
        plane: Plane,
        position_mm: Any,
        pitch_deg: Any = 0.0,
        yaw_deg: Any = 0.0,
    ) -> AtlasPlanes:
        """The planes of *atlas* cut along *plane* at *position_mm*,
        *pitch_deg* and *yaw_deg*: numbers for one plane, arrays (broadcast
        against each other) for many. ``ValueError`` for a value that is not
        finite."""
        given = np.broadcast_arrays(
            *(np.asarray(value, dtype=np.float64) for value in (position_mm, pitch_deg, yaw_deg))
        )
        if not all(np.isfinite(values).all() for values in given):
            raise ValueError("position_mm, pitch_deg and yaw_deg are finite numbers")
        position, pitch, yaw = (np.array(values, dtype=np.float64) for values in given)
        return cls(atlas, plane, position, pitch, yaw)

    def __getitem__(self, index: Any) -> AtlasPlanes:
        """The planes at *index* of the batch, as numpy indexes an array."""
        return AtlasPlanes(
            self.atlas,
            self.plane,
            np.asarray(self.position_mm[index]),
            np.asarray(self.pitch_deg[index]),
            np.asarray(self.yaw_deg[index]),
        )

    def __repr__(self) -> str:
        height, width = self.grid_shape
        x_um, y_um = self.px_um
        name = getattr(self.atlas, "atlas_name", "atlas")
        if self.batch_shape:
            where = f"{int(np.prod(self.batch_shape))} planes {self.batch_shape}"
        else:
            where = (
                f"{float(self.position_mm):.3f} mm pitch {float(self.pitch_deg):g} "
                f"yaw {float(self.yaw_deg):g}"
            )
        return (
            f"AtlasPlanes({name} {self.plane}: {where}; grid {height} x {width} px "
            f"(rows x columns) at {y_um:g} x {x_um:g} um)"
        )

    @functools.cached_property
    def space(self) -> AtlasSpaceContext:
        """The atlas's axes and grid (:func:`~langslice.core.space.atlas_space_context`), found
        once: finding them reads the atlas's template, which BrainGlobe's atlas opens from the
        disk on every read."""
        return atlas_space_context(self.atlas)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """The shape of the batch of planes: ``()`` for one plane."""
        return tuple(int(n) for n in self.position_mm.shape)

    def slice_planes(self) -> tuple[SlicePlane, ...]:
        """Each plane as a :class:`SlicePlane` (position and cutting angles),
        the batch flattened in order."""
        return tuple(
            SlicePlane(position, pitch, yaw) for position, pitch, yaw in self._placements()
        )

    @property
    def grid_shape(self) -> tuple[int, int]:
        """``(rows, columns)`` of a plane's native grid, oriented for display."""
        shape = self.space.shape
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        if shown_transposed(self.plane):
            return shape[col_axis], shape[row_axis]
        return shape[row_axis], shape[col_axis]

    @property
    def px_um(self) -> tuple[float, float]:
        """Micrometres of one native pixel along ``(x, y)``."""
        resolution = self.space.resolution_um
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        if shown_transposed(self.plane):
            return float(resolution[row_axis]), float(resolution[col_axis])
        return float(resolution[col_axis]), float(resolution[row_axis])

    def _placements(self) -> Iterator[tuple[float, float, float]]:
        for position, pitch, yaw in zip(
            self.position_mm.ravel(), self.pitch_deg.ravel(), self.yaw_deg.ravel(), strict=True
        ):
            yield float(position), float(pitch), float(yaw)

    def _basis(self, position_mm: float, pitch_deg: float, yaw_deg: float) -> _Basis:
        context = self.space
        normal_axis, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        shape = context.shape
        rotation = build_rotation_matrix(pitch_deg, yaw_deg, row_axis=row_axis, col_axis=col_axis)
        res = np.asarray([r / 1000.0 for r in context.resolution_um], dtype=np.float64)
        basis_row = np.zeros(3)
        basis_row[row_axis] = 1.0
        basis_col = np.zeros(3)
        basis_col[col_axis] = 1.0
        centre = np.zeros(3)
        centre[normal_axis] = plane_normal_index(
            self.atlas, position_mm, self.plane, pitch_deg, yaw_deg
        )
        centre[row_axis] = (shape[row_axis] - 1) / 2.0
        centre[col_axis] = (shape[col_axis] - 1) / 2.0
        return _Basis(
            centre=centre,
            step_row=(rotation @ basis_row) * res[row_axis] / res,
            step_col=(rotation @ basis_col) * res[col_axis] / res,
            on_voxel_plane=voxel_plane_index(
                self.atlas, position_mm, self.plane, pitch_deg, yaw_deg
            ),
        )

    def _raw_shape(self) -> tuple[int, int]:
        shape = self.space.shape
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        return shape[row_axis], shape[col_axis]

    def _batched(self, per_plane: list[np.ndarray]) -> np.ndarray:
        return np.stack(per_plane).reshape(*self.batch_shape, *per_plane[0].shape)

    def pixel_to_index(self, order: PixelOrder = "xy") -> np.ndarray:
        """``(*batch, 3, 3)``: a native pixel to its atlas voxel index (three
        axes, atlas array order, voxel centres at whole numbers). *order* says
        how the pixel is written: ``xy`` for ``[x, y, 1]``, ``row_col`` for
        ``[row, col, 1]`` (the map files' convention). The plane sampled is
        exactly this one. ``ValueError`` for a flat plane outside the volume."""
        height, width = self._raw_shape()
        transposed = shown_transposed(self.plane)
        maps = []
        for placement in self._placements():
            basis = self._basis(*placement)
            origin = (
                basis.centre
                - (height - 1) / 2.0 * basis.step_row
                - (width - 1) / 2.0 * basis.step_col
            )
            down, across = basis.step_row, basis.step_col
            if transposed:
                down, across = across, down
            first, second = (across, down) if order == "xy" else (down, across)
            maps.append(np.column_stack([first, second, origin]))
        return self._batched(maps)

    def pixel_to_um(self, order: PixelOrder = "xy") -> np.ndarray:
        """``(*batch, 3, 3)``: a native pixel (*order* as
        :meth:`pixel_to_index`) to its point in atlas micrometres, the atlas's
        axis order, voxel ``i``'s centre at ``i * resolution``."""
        resolution = np.asarray(self.space.resolution_um, dtype=np.float64)
        return np.diag(resolution) @ self.pixel_to_index(order)

    def onto_plane(self, points_um: Any) -> tuple[np.ndarray, np.ndarray]:
        """One plane: atlas-micrometre points ``(..., 3)`` (the atlas's axis
        order) as the native pixel ``(x, y)`` each lies over, ``(..., 2)``,
        and how far each lies off the plane along its normal, um ``(...)``.
        ``ValueError`` for a batch of planes."""
        maps = self.pixel_to_um().reshape(-1, 3, 3)
        if len(maps) != 1:
            raise ValueError("onto_plane takes one plane")
        to_um = maps[0]
        span = to_um[:, :2]
        normal = np.cross(span[:, 0], span[:, 1])
        normal /= np.linalg.norm(normal)
        offset = np.asarray(points_um, dtype=np.float64) - to_um[:, 2]
        return offset @ np.linalg.pinv(span).T, offset @ normal

    def points_um(self, xy: Any, *, xy_per_plane: bool = False) -> np.ndarray:
        """Native pixels *xy* (as :meth:`sample` takes them) in atlas
        micrometres, ``(*batch, ..., 3)``."""
        points, shape = self._points(np.asarray(xy, dtype=np.float64), xy_per_plane)
        to_um = self.pixel_to_um().reshape(-1, 3, 3)
        out = [
            held[..., 0, None] * matrix[:, 0] + held[..., 1, None] * matrix[:, 1] + matrix[:, 2]
            for held, matrix in zip(points, to_um, strict=True)
        ]
        return np.stack(out).reshape(*self.batch_shape, *shape, 3)

    def index_grid(self) -> np.ndarray:
        """``(*batch, 3, rows, columns)``: the atlas voxel index of every pixel
        of the native grid. Use it to read any volume registered with the
        atlas but stored on its own grid at the same points."""
        return self._batched(
            [self._grid_coords(self._basis(*placement)) for placement in self._placements()]
        )

    def _grid_coords(self, basis: _Basis) -> np.ndarray:
        height, width = self._raw_shape()
        rows = (np.arange(height, dtype=np.float64) - (height - 1) / 2.0)[:, None]
        cols = (np.arange(width, dtype=np.float64) - (width - 1) / 2.0)[None, :]
        coords = np.empty((3, height, width), dtype=np.float64)
        for axis in range(3):
            coords[axis] = (
                basis.centre[axis] + rows * basis.step_row[axis] + cols * basis.step_col[axis]
            )
        if shown_transposed(self.plane):
            coords = np.swapaxes(coords, 1, 2)
        return np.ascontiguousarray(coords)

    def _point_coords(self, basis: _Basis, xy: np.ndarray, *, snapped: bool) -> np.ndarray:
        """``(3, ...)`` index coordinates of native pixels *xy*, voxel-rule planes *snapped*."""
        height, width = self._raw_shape()
        down, across = (
            (xy[..., 0], xy[..., 1])
            if shown_transposed(self.plane)
            else (
                xy[..., 1],
                xy[..., 0],
            )
        )
        rows = down - (height - 1) / 2.0
        cols = across - (width - 1) / 2.0
        centre = basis.centre
        if snapped and basis.on_voxel_plane is not None:
            centre = centre.copy()
            centre[plane_axes(self.atlas, self.plane)[0]] = float(basis.on_voxel_plane)
        return np.stack(
            [
                centre[axis] + rows * basis.step_row[axis] + cols * basis.step_col[axis]
                for axis in range(3)
            ]
        )

    def _per_plane(self, shape: tuple[int, ...], per_plane: bool) -> tuple[int, ...]:
        """The shape of one plane's points for an *xy* of *shape*."""
        if not shape or shape[-1] != 2:
            raise ValueError("xy is (..., 2) native pixels [x, y]")
        lead = len(self.batch_shape) if per_plane else 0
        if per_plane and tuple(shape[:lead]) != self.batch_shape:
            raise ValueError(
                f"xy_per_plane: xy leads with the planes' shape {self.batch_shape}; "
                f"got {tuple(shape)}"
            )
        return tuple(shape[lead:-1])

    def _points(self, xy: np.ndarray, per_plane: bool) -> tuple[list[np.ndarray], tuple[int, ...]]:
        """*xy* as one ``(..., 2)`` array per plane of the flat batch, and one plane's shape."""
        shape = self._per_plane(tuple(xy.shape), per_plane)
        count = int(np.prod(self.batch_shape))
        if per_plane:
            return list(xy.reshape(count, *shape, 2)), shape
        return [xy] * count, shape

    def sample(
        self,
        what: Any = "template",
        xy: Any = None,
        *,
        order: int = 1,
        xy_per_plane: bool = False,
    ) -> np.ndarray:
        """What the atlas holds on the planes.

        Parameters
        ----------
        what
            ``annotation``: the region ids, exact, by nearest label. An image
            name of the atlas (``template``, an additional reference, or
            ``nissl`` for its Nissl image where it has one, else its
            template): float32. A :class:`~langslice.core.atlas.regions.RegionSet`:
            how much of each point each region covers, ``(*batch, R, ...)``
            float32. A 3-D array on the atlas's grid: a volume of the caller's
            own.
        xy
            None: every pixel of the native grid, ``(*batch, rows, columns)``.
            Else native pixels ``[x, y]`` to sample at, ``(..., 2)``, the same
            points on every plane; the result is ``(*batch, ...)``.
        order
            The interpolation: 0 nearest, 1 linear, 3 cubic spline (images
            only). Ids ignore it. For regions, 0 is in or out and 1 the
            linear mix of the eight voxels around the point.
        xy_per_plane
            True when *xy* is ``(*batch, ..., 2)``: each plane has points of
            its own (a candidate transform per plane).

        A plane the voxel rule reads off the grid
        (:class:`langslice.core.atlas.load.VOXEL_PLANE_TOLERANCE`) is that voxel
        plane; every other is sampled. Outside the volume reads zero.
        ``ValueError`` for an image the atlas does not have, a region with a
        side of the picture (a plane alone has no picture), or a flat plane
        outside the volume.
        """
        source = self._source(what)
        if xy is None:
            return self._batched(
                [
                    self._plane(source, self._basis(*placement), placement, order)
                    for placement in self._placements()
                ]
            )
        points, _shape = self._points(np.asarray(xy, dtype=np.float64), xy_per_plane)
        sampled = [
            self._values(
                source, self._point_coords(self._basis(*placement), held, snapped=True), order
            )
            for placement, held in zip(self._placements(), points, strict=True)
        ]
        return self._batched(sampled)

    def _source(self, what: Any) -> tuple[str, Any]:
        """``(kind, held)`` of *what*: ``ids``, ``image``, ``regions`` or ``volume``."""
        if isinstance(what, str):
            if what == ANNOTATION:
                return "ids", None
            return "image", resolve_image(self.atlas, what)
        if isinstance(what, np.ndarray):
            if tuple(what.shape) != tuple(self.space.shape):
                raise ValueError("a volume of your own has the atlas volume's shape")
            return "volume", what
        if any(side not in (None, *HEMISPHERES) for side in what.sides):
            raise ValueError(
                "a side of the picture needs a placed section; on a plane alone name "
                f"a hemisphere ({LEFT} or {RIGHT})"
            )
        return "regions", what

    def _plane(
        self,
        source: tuple[str, Any],
        basis: _Basis,
        placement: tuple[float, float, float],
        order: int,
    ) -> np.ndarray:
        kind, held = source
        if kind == "ids":
            ids, _index = compact_annotation(self.atlas)
            return ids[self._index_plane(basis, placement)]
        if kind == "regions":
            return self._occupancy(held, self._grid_coords(basis), order)
        if basis.on_voxel_plane is not None:
            volume = np.asarray(held if kind == "volume" else image_volume(self.atlas, held))
            plane = voxel_plane(volume, self.atlas, basis.on_voxel_plane, self.plane)
            whole = kind == "volume" and order == 0 and volume.dtype.kind in "biu"
            return np.asarray(plane, dtype=volume.dtype if whole else np.float32)
        return self._values(source, self._grid_coords(basis), order)

    def _resolve_regions(self, regions: Any) -> Any:
        if hasattr(regions, "membership") and hasattr(regions, "sides"):
            return regions
        from langslice.core.atlas.regions import RegionSet

        return RegionSet.of(self.atlas, regions)

    def masks(
        self,
        regions: Any,
        *,
        xy: Any = None,
        xy_per_plane: bool = False,
    ) -> np.ndarray:
        """``(*batch, R, *grid_or_points)`` bool: per-region membership masks with
        each entry's hemisphere side applied.

        *regions* is a :class:`~langslice.core.atlas.regions.RegionSet` or
        region names/ids resolved against this atlas. *xy* and *xy_per_plane*
        work as in :meth:`sample`.
        """
        resolved = self._resolve_regions(regions)
        if len(resolved.sides) == 0:
            target: tuple[int, ...]
            if xy is None:
                target = self.grid_shape
            else:
                target = self._per_plane(tuple(np.asarray(xy).shape), xy_per_plane)
            return np.zeros((*self.batch_shape, 0, *target), dtype=bool)
        sampled = self.sample(resolved, xy=xy, order=0, xy_per_plane=xy_per_plane)
        return sampled > 0

    def mask(
        self,
        regions: Any,
        *,
        xy: Any = None,
        xy_per_plane: bool = False,
    ) -> np.ndarray:
        """``(*batch, *grid_or_points)`` bool: union mask across all entries
        of *regions* with each entry's hemisphere side applied (:meth:`masks`)."""
        per_region = self.masks(regions, xy=xy, xy_per_plane=xy_per_plane)
        return np.asarray(per_region.any(axis=len(self.batch_shape)), dtype=bool)

    def _index_plane(self, basis: _Basis, placement: tuple[float, float, float]) -> np.ndarray:
        """One plane's dense annotation indices on the native grid, the latest kept."""
        _ids, index_volume = compact_annotation(self.atlas)
        if basis.on_voxel_plane is not None:
            return np.asarray(
                voxel_plane(index_volume, self.atlas, basis.on_voxel_plane, self.plane)
            )
        key = atlas_key(
            cast("dict[Any, Any]", _annotation_plane_cache),
            _annotation_plane_lock,
            self.atlas,
            *placement,
            str(self.plane),
        )
        with _annotation_plane_lock:
            index = _annotation_plane_cache.get(key)
            if index is not None:
                _annotation_plane_cache.move_to_end(key)
        if index is None:
            index = np.ascontiguousarray(
                sample_points(index_volume, self._grid_coords(basis), order=0, prefilter=False)
            )
            with _annotation_plane_lock:
                _annotation_plane_cache[key] = index
                while len(_annotation_plane_cache) > memory_scaled(ANNOTATION_PLANE_CACHE_BASE):
                    _annotation_plane_cache.popitem(last=False)
        return index

    def _values(self, source: tuple[str, Any], coords: np.ndarray, order: int) -> np.ndarray:
        """*source* at index coordinates *coords* (``(3, ...)``), on the CPU."""
        kind, held = source
        if kind == "ids":
            ids, index_volume = compact_annotation(self.atlas)
            return ids[sample_points(index_volume, coords, order=0, prefilter=False)]
        if kind == "regions":
            return self._occupancy(held, coords, order)
        whole = np.asarray(held) if kind == "volume" else None
        if whole is not None and order == 0 and whole.dtype.kind in "biu":
            return _gathered(whole, coords)
        if kind == "image" and order > 1:
            sampled = sample_points(
                filtered_volume(self.atlas, held, order), coords, order=order, prefilter=False
            )
        else:
            volume = (
                np.ascontiguousarray(np.asarray(held), dtype=np.float32)
                if kind == "volume"
                else image_volume(self.atlas, held)
            )
            sampled = sample_points(volume, coords, order=order, prefilter=True)
        return np.asarray(sampled, dtype=np.float32)

    def _occupancy(self, regions: RegionSet, coords: np.ndarray, order: int) -> np.ndarray:
        """``(R, ...)`` float32: how much of each point of *coords* each of *regions* covers."""
        ids, index_volume = compact_annotation(self.atlas)
        member = regions.membership(ids).astype(np.float32)
        if order == 0:
            covered = member[sample_points(index_volume, coords, order=0, prefilter=False)]
        else:
            covered = np.zeros((*coords.shape[1:], member.shape[1]), dtype=np.float32)
            for index, weight in corner_weights(coords):
                near = np.asarray(gather_voxels(index_volume, index), dtype=np.intp)
                covered += np.asarray(weight, dtype=np.float32)[..., None] * member[near]
            covered *= inside_volume(index_volume.shape, coords)[..., None]
        covered = np.moveaxis(covered, -1, 0)
        if any(regions.sides):
            left = self.left_of_voxels(coords)
            for row, side in enumerate(regions.sides):
                if side is not None:
                    covered[row] *= left if side == LEFT else ~left
        return covered

    def left_hemisphere(self, xy: Any = None, *, xy_per_plane: bool = False) -> np.ndarray:
        """Which points lie in the animal's left hemisphere: ``(*batch, rows,
        columns)`` bool for the native grid, ``(*batch, ...)`` for native
        pixels *xy* (as :meth:`sample` takes them).

        The medio-lateral axis and which of its ends is the left come from the
        atlas orientation through ``brainglobe_space``
        (:func:`langslice.core.space.atlas_space_context`). The halves are
        split where BrainGlobe splits a symmetric atlas (index ``round(n_ml /
        2)`` starts the second half); an atlas whose metadata says it is not
        symmetric is split by its own ``hemispheres`` volume. Which half BrainGlobe's
        volume numbers as "left" is not used: its own docstring and code disagree about it.
        """
        if xy is None:
            return self._batched(
                [
                    self.left_of_voxels(self._grid_coords(self._basis(*placement)))
                    for placement in self._placements()
                ]
            )
        points, _shape = self._points(np.asarray(xy, dtype=np.float64), xy_per_plane)
        return self._batched(
            [
                self.left_of_voxels(
                    self._point_coords(self._basis(*placement), held, snapped=False)
                )
                for placement, held in zip(self._placements(), points, strict=True)
            ]
        )

    def left_of_voxels(self, coords: np.ndarray) -> np.ndarray:
        """Which atlas voxel index coordinates *coords* (``(3, ...)``) lie in the
        animal's left hemisphere.
        """
        context = self.space
        axis = context.ml_axis_index
        ml = np.asarray(coords[axis], dtype=np.float64)
        count = context.shape[axis]
        high = ml >= (round(count / 2) - 0.5)
        if not self.splits_at_midline:
            index = np.rint(coords).astype(np.intp)
            for k, size in enumerate(context.shape):
                np.clip(index[k], 0, size - 1, out=index[k])
            values = np.asarray(self.atlas.hemispheres)[index[0], index[1], index[2]]
            present = [int(v) for v in np.unique(values) if v]
            if len(present) < 2:
                high = ml >= (count / 2.0 - 0.5)
            else:
                means = {v: float(ml[values == v].mean()) for v in present}
                high = values == max(means, key=lambda v: means[v])
        return high if self.left_is_high_index else ~high

    @property
    def splits_at_midline(self) -> bool:
        """Whether :meth:`left_of_voxels` splits the hemispheres at the middle of the
        medio-lateral axis, each point by its own index (any batch of points gets the same
        answer for it), rather than by the atlas's own ``hemispheres`` volume, whose answer
        depends on the batch: an atlas not marked asymmetric, or without that volume. The
        volume is read only for an atlas marked asymmetric: BrainGlobe's atlas opens it from
        the disk on every read, which a caller splitting tile by tile would pay each time."""
        metadata = getattr(self.atlas, "metadata", None) or {}
        return (
            metadata.get("symmetric", True) is not False
            or getattr(self.atlas, "hemispheres", None) is None
        )

    @property
    def left_is_high_index(self) -> bool:
        """Whether the atlas's medio-lateral axis runs from the animal's right
        to its left, so the left hemisphere holds the larger indices."""
        context = self.space
        return str(context.space.origin[context.ml_axis_index]) == "r"


def _gathered(volume: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """*volume*'s voxels nearest *coords* (``(3, ...)``), as stored; 0 off the volume."""
    nearest = np.rint(np.asarray(coords)).astype(np.int64)
    shape = np.asarray(volume.shape).reshape((3,) + (1,) * (nearest.ndim - 1))
    inside = np.all((nearest >= 0) & (nearest < shape), axis=0)
    out = np.zeros(nearest.shape[1:], dtype=volume.dtype)
    out[inside] = volume[nearest[0][inside], nearest[1][inside], nearest[2][inside]]
    return out
