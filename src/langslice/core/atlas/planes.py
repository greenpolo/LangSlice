"""Atlas planes: where a cut lies in a BrainGlobe atlas, and what the atlas
holds there.

:class:`AtlasPlanes` is the one definition of a plane through the atlas: a
position along the slicing axis and two cutting angles, or many of them at
once. Every plane LangSlice draws, fits against or maps is one of these, and
its geometry (:meth:`AtlasPlanes.pixel_to_index`, :meth:`AtlasPlanes.pixel_to_um`)
and its samples (:meth:`AtlasPlanes.sample`) are derived here and nowhere
else.

The rotation construction is adapted from `brainglobe-registration
<https://github.com/brainglobe/brainglobe-registration>`_, copyright the
BrainGlobe developers, BSD-3-Clause: the Euler-angle rotation matrix of
``brainglobe_registration.utils.transforms.create_rotation_matrix``. One
deliberate departure from upstream: **sample the plane, don't rotate the
volume.** Upstream rotates the whole atlas volume (dask ``affine_transform``)
and then takes a z slice; here the points of a plane are sampled
(:mod:`langslice.core.atlas.sampling`), three orders of magnitude cheaper.

Angle convention (defined on the raw atlas axes, before any display swap):

* ``pitch_deg`` rotates about the plane's **column** axis. For a coronal plane
  in an ``asr``-style atlas that is the ML axis, i.e. the usual "cutting angle"
  that makes the section tilt anterior-dorsal / posterior-ventral. A pitched
  plane is still left-right symmetric.
* ``yaw_deg`` rotates about the plane's **row** axis (DV for coronal), i.e. the
  section samples a more anterior AP level on one side than the other. This is
  the *only* component that breaks left-right symmetry.

Both are right-handed rotations in the atlas index frame, applied pitch first.

Pixels: a plane's native grid is the atlas's own voxel grid on that plane,
oriented for display (:func:`langslice.core.space.shown_transposed`). A pixel
is ``[x, y]``, ``x`` along the columns and ``y`` down the rows, pixel centres
at whole numbers, the convention every placement matrix uses.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping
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
    device_volume,
    filtered_volume,
    gather_voxels,
    image_volume,
    inside_volume,
    nearest_voxels,
    sample_points,
    sample_points_on_device,
    unsigned_index,
)
from langslice.core.space import (
    Plane,
    as_plane,
    atlas_space_context,
    shown_transposed,
    slice_axis_index,
)
from langslice.runtime.machine import memory_scaled
from langslice.runtime.slots import gpu_turn

if TYPE_CHECKING:
    from langslice.core.atlas.regions import RegionSet

PixelOrder = Literal["xy", "row_col"]
CPU = "cpu"
LEFT = "left"
RIGHT = "right"
HEMISPHERES: tuple[str, str] = (LEFT, RIGHT)
ANNOTATION_PLANE_CACHE_BASE = 256
DEVICE_CHUNK_POINTS = 1 << 23
_annotation_plane_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_annotation_plane_lock = threading.RLock()


def plane_axes(atlas: Any, plane: Plane = "coronal") -> tuple[int, int, int]:
    """``(normal_axis, row_axis, col_axis)`` of *plane* in atlas array order.

    Row/col are the two non-normal axes in ascending index order, which is the
    layout :func:`numpy.take` produces and therefore what
    :func:`langslice.core.atlas.load.voxel_plane` starts from.
    """
    context = atlas_space_context(atlas)
    normal = slice_axis_index(context, plane)
    row, col = (a for a in range(3) if a != normal)
    return normal, row, col


def build_rotation_matrix(
    pitch_deg: float, yaw_deg: float, *, row_axis: int, col_axis: int
) -> np.ndarray:
    """3x3 rotation: *pitch_deg* about *col_axis*, then *yaw_deg* about *row_axis*.

    Extrinsic (fixed-frame) composition, so the returned matrix is
    ``R_yaw @ R_pitch``. Axes are atlas array axes, not anatomical names.
    """
    letters = "".join("xyz"[axis] for axis in (col_axis, row_axis))
    return np.asarray(
        Rotation.from_euler(letters, [pitch_deg, yaw_deg], degrees=True).as_matrix(),
        dtype=np.float64,
    )


def is_tensor(value: Any) -> bool:
    """Whether *value* is a torch tensor, told without importing torch."""
    return type(value).__module__.split(".")[0] == "torch"


@dataclass(frozen=True)
class PlaneCut:
    """Where one plane cuts an atlas: the geometry of a placement, without
    the atlas, so it can be stored and compared.

    Attributes
    ----------
    plane
        The slicing plane: ``coronal``, ``sagittal`` or ``horizontal``.
    position_mm
        Atlas millimetres along the slicing axis, where the plane crosses the
        volume's in-plane centre.
    pitch_deg, yaw_deg
        The cutting angles, in the module's convention.
    """

    plane: Plane
    position_mm: float
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0

    def on(self, atlas: Any) -> AtlasPlanes:
        """This plane through *atlas* (:class:`AtlasPlanes`, one plane)."""
        return AtlasPlanes.at(atlas, self.plane, self.position_mm, self.pitch_deg, self.yaw_deg)

    @property
    def angles(self) -> tuple[float, float]:
        """``(pitch_deg, yaw_deg)``."""
        return self.pitch_deg, self.yaw_deg

    def to_dict(self) -> dict[str, Any]:
        """The cut as the four keys a stored placement holds."""
        return {
            "position_mm": float(self.position_mm),
            "plane": self.plane,
            "pitch_deg": float(self.pitch_deg),
            "yaw_deg": float(self.yaw_deg),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PlaneCut:
        """The cut :meth:`to_dict` wrote; ``ValueError`` for an unknown plane."""
        return cls(
            plane=as_plane(str(value["plane"])),
            position_mm=float(value["position_mm"]),
            pitch_deg=float(value["pitch_deg"]),
            yaw_deg=float(value["yaw_deg"]),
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
    """One plane in volume index coordinates: raw plane pixel ``(r, c)`` (the
    lower in-plane atlas axis down the rows, before any display swap) sits at
    ``centre + (r - (H - 1) / 2) * step_row + (c - (W - 1) / 2) * step_col``.
    ``on_voxel_plane`` is the voxel plane a flat plane lies on, None for any
    other (:class:`langslice.core.atlas.load.VOXEL_PLANE_TOLERANCE`)."""

    centre: np.ndarray
    step_row: np.ndarray
    step_col: np.ndarray
    on_voxel_plane: int | None


@dataclass(frozen=True, eq=False)
class AtlasPlanes:
    """Planes through an atlas at placements: one, or many at once.

    Make them with :meth:`at`. ``position_mm``, ``pitch_deg`` and ``yaw_deg``
    are arrays of one shape, the planes' :attr:`batch_shape` (``()`` for one
    plane made from plain numbers); every result leads with that shape.

    Attributes
    ----------
    atlas
        The BrainGlobe atlas.
    plane
        The slicing plane: ``coronal``, ``sagittal`` or ``horizontal``.
    position_mm
        Atlas millimetres along the slicing axis, where each plane crosses
        the volume's in-plane centre.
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

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """The shape of the batch of planes: ``()`` for one plane."""
        return tuple(int(n) for n in self.position_mm.shape)

    @property
    def cuts(self) -> list[PlaneCut]:
        """Each plane's geometry without the atlas (:class:`PlaneCut`), the
        batch flattened in order: what a record stores of a placement."""
        return [
            PlaneCut(self.plane, position, pitch, yaw)
            for position, pitch, yaw in self._placements()
        ]

    def placements(self) -> tuple[PlaneCut, ...]:
        """Each plane's geometry without the atlas (:class:`PlaneCut`), the
        batch flattened in order."""
        return tuple(self.cuts)

    @property
    def grid_shape(self) -> tuple[int, int]:
        """``(rows, columns)`` of a plane's native grid, oriented for display."""
        shape = atlas_space_context(self.atlas).shape
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        if shown_transposed(self.plane):
            return shape[col_axis], shape[row_axis]
        return shape[row_axis], shape[col_axis]

    @property
    def px_um(self) -> tuple[float, float]:
        """Micrometres of one native pixel along ``(x, y)``."""
        resolution = atlas_space_context(self.atlas).resolution_um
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
        """One plane's basis. In-plane unit directions in physical space,
        expressed on the atlas axes, are converted to index steps one voxel
        wide along their own axis; dividing component-wise by the per-axis
        resolution keeps anisotropic atlases square. The plane sits at
        ``position_mm / resolution`` along the normal axis
        (:func:`langslice.core.atlas.load.plane_normal_index`), between voxel
        planes when the position is, at every cutting angle, zero included."""
        context = atlas_space_context(self.atlas)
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
        shape = atlas_space_context(self.atlas).shape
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
        resolution = np.asarray(atlas_space_context(self.atlas).resolution_um, dtype=np.float64)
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
        """``(3, ...)`` index coordinates of native pixels *xy* (``(..., 2)``);
        *snapped* puts a plane the voxel rule reads off the grid on its voxel
        plane, as its samples are."""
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
        """The shape of one plane's points for an *xy* of *shape*: all of it
        but the last axis when every plane shares the points, the axes after
        the batch's when each plane has its own."""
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
        """*xy* as one ``(..., 2)`` array per plane of the flattened batch,
        and the shape of the points of one plane."""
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
        device: str = CPU,
        xy_per_plane: bool = False,
    ) -> Any:
        """What the atlas holds on the planes.

        Parameters
        ----------
        what
            ``annotation``: the region ids, exact, by nearest label. An image
            name of the atlas (``template``, an additional reference, or
            ``nissl`` for its Nissl image where it has one, else its
            template): float32. A :class:`~langslice.core.atlas.regions.RegionSet`:
            how much of each point each region covers, ``(*batch, R, ...)``
            float32. A 3-D array or torch tensor on the atlas's grid: a volume
            of the caller's own.
        xy
            None: every pixel of the native grid, ``(*batch, rows, columns)``.
            Else native pixels ``[x, y]`` to sample at, ``(..., 2)``, the same
            points on every plane; the result is ``(*batch, ...)``. A torch
            tensor is sampled with torch on its device and the result is a
            tensor, differentiable in *xy* at *order* 1.
        order
            The interpolation: 0 nearest, 1 linear, 3 cubic spline (images on
            the CPU only). Ids ignore it. For regions, 0 is in or out and 1
            the linear mix of the eight voxels around the point.
        device
            ``cpu``, or a torch device such as ``cuda``: the work is done
            there with torch (a GPU takes a slot of the machine's GPU queue
            for the call) and comes back as numpy unless *xy* was a tensor.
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
        if is_tensor(xy) or device != CPU:
            return self._sample_on_device(source, xy, order, device, xy_per_plane)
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
        """``(kind, held)`` of *what*: ``ids``, ``image`` (its real name),
        ``regions`` or ``volume``."""
        if isinstance(what, str):
            if what == ANNOTATION:
                return "ids", None
            return "image", resolve_image(self.atlas, what)
        if isinstance(what, np.ndarray) or is_tensor(what):
            if tuple(what.shape) != tuple(atlas_space_context(self.atlas).shape):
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
        """One plane's whole native grid."""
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
        device: str = CPU,
    ) -> Any:
        """``(*batch, R, *grid_or_points)`` bool: per-region membership masks
        with each entry's hemisphere side applied.

        *regions* is a :class:`~langslice.core.atlas.regions.RegionSet` or
        region names/ids resolved against this atlas. *xy*, *xy_per_plane*
        and *device* work as in :meth:`sample` (returns a bool torch tensor
        when *xy* is a tensor, else a bool numpy array).
        """
        resolved = self._resolve_regions(regions)
        if len(resolved.sides) == 0:
            target: tuple[int, ...]
            if xy is None:
                target = self.grid_shape
            else:
                xy_shape = tuple(xy.shape) if is_tensor(xy) else tuple(np.asarray(xy).shape)
                target = self._per_plane(xy_shape, xy_per_plane)
            if xy is not None and is_tensor(xy):
                import torch

                return torch.zeros(
                    (*self.batch_shape, 0, *target), dtype=torch.bool, device=xy.device
                )
            return np.zeros((*self.batch_shape, 0, *target), dtype=bool)
        sampled = self.sample(resolved, xy=xy, order=0, device=device, xy_per_plane=xy_per_plane)
        return sampled > 0

    def mask(
        self,
        regions: Any,
        *,
        xy: Any = None,
        xy_per_plane: bool = False,
        device: str = CPU,
    ) -> Any:
        """``(*batch, *grid_or_points)`` bool: union mask across all entries
        of *regions* with each entry's hemisphere side applied (:meth:`masks`)."""
        per_region = self.masks(regions, xy=xy, xy_per_plane=xy_per_plane, device=device)
        axis = len(self.batch_shape)
        if is_tensor(per_region):
            return per_region.any(dim=axis)
        return np.asarray(per_region.any(axis=axis), dtype=bool)

    def _index_plane(
        self, basis: _Basis, placement: tuple[float, float, float], *, cache: bool = True
    ) -> np.ndarray:
        """One plane's dense annotation indices on the native grid, the last
        :data:`ANNOTATION_PLANE_CACHE_BASE` planes (times the machine's memory
        steps) kept when *cache* is True."""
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
            if cache:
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
        """``(R, ...)`` float32: how much of each point of *coords* each of
        *regions* covers, its side applied at the point."""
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

    def _sample_on_device(
        self, source: tuple[str, Any], xy: Any, order: int, device: str, per_plane: bool
    ) -> Any:
        """:meth:`sample` with torch: the planes in chunks of at most
        :data:`DEVICE_CHUNK_POINTS` points, on *xy*'s device when it is a
        tensor, else on *device*."""
        import torch

        kind, held = source
        as_tensor = is_tensor(xy)
        where = xy.device if as_tensor else torch.device(device)
        dtype = xy.dtype if as_tensor else torch.float64
        if xy is None:
            rows, columns = self.grid_shape
            grid_y, grid_x = torch.meshgrid(
                torch.arange(rows, dtype=dtype, device=where),
                torch.arange(columns, dtype=dtype, device=where),
                indexing="ij",
            )
            xy = torch.stack([grid_x, grid_y], dim=-1)
        elif not as_tensor:
            xy = torch.as_tensor(np.asarray(xy, dtype=np.float64), dtype=dtype, device=where)
        bases = [self._basis(*placement) for placement in self._placements()]
        shape = self._per_plane(tuple(xy.shape), per_plane)
        if per_plane:
            points = xy.reshape(len(bases), *shape, 2)
        else:
            points = xy.broadcast_to((len(bases), *xy.shape))
        size = max(1, int(np.prod(shape))) if shape else 1
        step = max(1, DEVICE_CHUNK_POINTS // size)
        normal_axis = plane_axes(self.atlas, self.plane)[0]
        centres = np.stack([basis.centre for basis in bases])
        for row, basis in enumerate(bases):
            if basis.on_voxel_plane is not None:
                centres[row, normal_axis] = float(basis.on_voxel_plane)
        frame = [
            torch.as_tensor(values, dtype=dtype, device=where)
            for values in (
                centres,
                np.stack([basis.step_row for basis in bases]),
                np.stack([basis.step_col for basis in bases]),
            )
        ]
        height, width = self._raw_shape()
        parts = []
        with gpu_turn(str(where)):
            for start in range(0, len(bases), step):
                chunk = points[start : start + step]
                down, across = (
                    (chunk[..., 0], chunk[..., 1])
                    if shown_transposed(self.plane)
                    else (chunk[..., 1], chunk[..., 0])
                )
                rows_off = down - (height - 1) / 2.0
                cols_off = across - (width - 1) / 2.0
                spread = (slice(start, start + step), *([None] * len(shape)))
                coords = torch.stack(
                    [
                        frame[0][:, axis][spread]
                        + rows_off * frame[1][:, axis][spread]
                        + cols_off * frame[2][:, axis][spread]
                        for axis in range(3)
                    ]
                )
                parts.append(self._device_values(kind, held, coords, order, where))
        values = torch.cat(parts, dim=1 if kind == "regions" else 0)
        if kind == "regions":
            count = int(values.shape[0])
            values = values.movedim(0, 1).reshape(*self.batch_shape, count, *shape)
        else:
            values = values.reshape(*self.batch_shape, *shape)
        if as_tensor:
            return values
        result = values.detach().cpu().numpy()
        return result if kind == "ids" else result.astype(np.float32)

    def _device_values(self, kind: str, held: Any, coords: Any, order: int, where: Any) -> Any:
        """*kind* at index coordinates *coords* (``(3, planes, ...)`` tensor);
        regions lead with their own axis."""
        import torch

        if kind in ("ids", "regions"):
            ids, _index = compact_annotation(self.atlas)
            volume = device_volume(self.atlas, ANNOTATION, str(where))
            if kind == "ids":
                near = unsigned_index(nearest_voxels(volume, coords))
                return torch.as_tensor(ids.astype(np.int64), device=where)[near]
            member = torch.as_tensor(
                held.membership(ids).astype(np.float32), dtype=coords.dtype, device=where
            )
            if order == 0:
                covered = member[unsigned_index(nearest_voxels(volume, coords))]
            else:
                covered = torch.zeros(
                    (*coords.shape[1:], member.shape[1]), dtype=coords.dtype, device=where
                )
                for index, weight in corner_weights(coords):
                    near = unsigned_index(gather_voxels(volume, index))
                    covered = covered + weight[..., None] * member[near]
                covered = covered * inside_volume(volume.shape, coords)[..., None]
            covered = covered.movedim(-1, 0)
            if any(held.sides):
                left = torch.as_tensor(
                    self.left_of_voxels(coords.detach().cpu().numpy()),
                    dtype=coords.dtype,
                    device=where,
                )
                scale = torch.stack(
                    [
                        torch.ones_like(left)
                        if side is None
                        else (left if side == LEFT else 1.0 - left)
                        for side in held.sides
                    ]
                )
                covered = covered * scale
            return covered
        if kind == "volume":
            volume = held if is_tensor(held) else torch.as_tensor(np.asarray(held), device=where)
        else:
            volume = device_volume(self.atlas, held, str(where))
        return sample_points_on_device(volume, coords, order=order)

    def left_hemisphere(self, xy: Any = None, *, xy_per_plane: bool = False) -> np.ndarray:
        """Which points lie in the animal's left hemisphere: ``(*batch, rows,
        columns)`` bool for the native grid, ``(*batch, ...)`` for native
        pixels *xy* (as :meth:`sample` takes them).

        The medio-lateral axis and which of its ends is the left come from the
        atlas orientation through ``brainglobe_space``
        (:func:`langslice.core.space.atlas_space_context`). The halves are
        split where BrainGlobe splits a symmetric atlas
        (``BrainGlobeAtlas.hemispheres``: index ``round(n_ml / 2)`` starts the
        second half); an atlas whose metadata says it is not symmetric is
        split by its own ``hemispheres`` volume. Which half BrainGlobe's
        volume numbers as "left" is not used: its own docstring and code
        disagree about it."""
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
        """Which atlas voxel index coordinates *coords* (``(3, ...)``, the
        atlas's axis order) lie in the animal's left hemisphere."""
        context = atlas_space_context(self.atlas)
        axis = context.ml_axis_index
        ml = np.asarray(coords[axis], dtype=np.float64)
        count = context.shape[axis]
        metadata = getattr(self.atlas, "metadata", None) or {}
        hemispheres = getattr(self.atlas, "hemispheres", None)
        high = ml >= (round(count / 2) - 0.5)
        if metadata.get("symmetric", True) is False and hemispheres is not None:
            index = np.rint(coords).astype(np.intp)
            for k, size in enumerate(context.shape):
                np.clip(index[k], 0, size - 1, out=index[k])
            values = np.asarray(hemispheres)[index[0], index[1], index[2]]
            present = [int(v) for v in np.unique(values) if v]
            if len(present) < 2:
                high = ml >= (count / 2.0 - 0.5)
            else:
                means = {v: float(ml[values == v].mean()) for v in present}
                high = values == max(means, key=lambda v: means[v])
        return high if self.left_is_high_index else ~high

    @property
    def left_is_high_index(self) -> bool:
        """Whether the atlas's medio-lateral axis runs from the animal's right
        to its left, so the left hemisphere holds the larger indices."""
        context = atlas_space_context(self.atlas)
        return str(context.space.origin[context.ml_axis_index]) == "r"

    def areas_mm2(self, regions: Any, *, device: str = CPU) -> np.ndarray:
        """``(*batch, R)``: the area each of *regions* (descendants and side
        included) covers on each plane, in square millimetres: its pixels on
        the native grid times a pixel's area.

        *regions* is a :class:`~langslice.core.atlas.regions.RegionSet` or
        region names/ids resolved against this atlas. *device* defaults to
        ``cpu``; a torch device (such as ``cuda``) runs in memory-bounded
        chunks under :func:`~langslice.runtime.slots.gpu_turn`.
        """
        resolved = self._resolve_regions(regions)
        if any(side not in (None, *HEMISPHERES) for side in resolved.sides):
            raise ValueError(
                "a side of the picture needs a placed section; on a plane alone name "
                f"a hemisphere ({LEFT} or {RIGHT})"
            )
        n_regions = len(resolved.sides)
        total_planes = int(np.prod(self.batch_shape))
        if n_regions == 0 or total_planes == 0:
            return np.zeros((*self.batch_shape, n_regions), dtype=np.float64)
        if str(device) != CPU:
            return self._areas_mm2_on_device(resolved, str(device))
        ids, _index = compact_annotation(self.atlas)
        member = resolved.membership(ids).astype(np.float64)
        x_um, y_um = self.px_um
        pixel_mm2 = x_um * y_um / 1e6
        keep_cached = total_planes <= memory_scaled(ANNOTATION_PLANE_CACHE_BASE)
        areas = []
        for placement in self._placements():
            basis = self._basis(*placement)
            index = np.asarray(self._index_plane(basis, placement, cache=keep_cached))
            counts: dict[str | None, np.ndarray] = {
                None: np.bincount(index.ravel(), minlength=len(ids))
            }
            if any(resolved.sides):
                left = self.left_of_voxels(self._grid_coords(basis))
                counts[LEFT] = np.bincount(index[left], minlength=len(ids))
                counts[RIGHT] = counts[None] - counts[LEFT]
            areas.append(
                np.array(
                    [
                        float(counts[side] @ member[:, column]) * pixel_mm2
                        for column, side in enumerate(resolved.sides)
                    ]
                )
            )
        return self._batched(areas)

    def _areas_mm2_on_device(self, resolved: Any, device: str) -> np.ndarray:
        """Chunked torch implementation of :meth:`areas_mm2`."""
        import torch

        where = torch.device(device)
        ids, _index = compact_annotation(self.atlas)
        n_ids = len(ids)
        member = torch.as_tensor(
            resolved.membership(ids).astype(np.float64), dtype=torch.float64, device=where
        )
        x_um, y_um = self.px_um
        pixel_mm2 = x_um * y_um / 1e6
        rows, columns = self.grid_shape
        height, width = self._raw_shape()
        bases = [self._basis(*placement) for placement in self._placements()]
        step = max(1, DEVICE_CHUNK_POINTS // max(1, rows * columns))
        normal_axis = plane_axes(self.atlas, self.plane)[0]
        centres = np.stack([basis.centre for basis in bases])
        for row, basis in enumerate(bases):
            if basis.on_voxel_plane is not None:
                centres[row, normal_axis] = float(basis.on_voxel_plane)
        centres_t = torch.as_tensor(centres, dtype=torch.float64, device=where)
        step_row_t = torch.as_tensor(
            np.stack([basis.step_row for basis in bases]), dtype=torch.float64, device=where
        )
        step_col_t = torch.as_tensor(
            np.stack([basis.step_col for basis in bases]), dtype=torch.float64, device=where
        )
        grid_y, grid_x = torch.meshgrid(
            torch.arange(rows, dtype=torch.float64, device=where),
            torch.arange(columns, dtype=torch.float64, device=where),
            indexing="ij",
        )
        down, across = (grid_x, grid_y) if shown_transposed(self.plane) else (grid_y, grid_x)
        rows_off = down - (height - 1) / 2.0
        cols_off = across - (width - 1) / 2.0
        needs_sides = any(resolved.sides)
        context = atlas_space_context(self.atlas)
        ml_axis = context.ml_axis_index
        ml_count = context.shape[ml_axis]
        metadata = getattr(self.atlas, "metadata", None) or {}
        symmetric = (
            metadata.get("symmetric", True) is not False
            or getattr(self.atlas, "hemispheres", None) is None
        )
        midline = round(ml_count / 2) - 0.5
        parts: list[np.ndarray] = []
        with gpu_turn(str(where)):
            volume = device_volume(self.atlas, ANNOTATION, str(where))
            for start in range(0, len(bases), step):
                stop = min(start + step, len(bases))
                chunk_len = stop - start
                spread = (slice(start, stop), None, None)
                coords = torch.stack(
                    [
                        centres_t[:, axis][spread]
                        + rows_off * step_row_t[:, axis][spread]
                        + cols_off * step_col_t[:, axis][spread]
                        for axis in range(3)
                    ]
                )
                near = unsigned_index(nearest_voxels(volume, coords))
                offsets = (
                    torch.arange(chunk_len, dtype=torch.int64, device=where)[:, None, None] * n_ids
                )
                flat_all = (near + offsets).reshape(-1)
                all_counts = (
                    torch.bincount(flat_all, minlength=chunk_len * n_ids)
                    .reshape(chunk_len, n_ids)
                    .to(torch.float64)
                )
                all_areas = all_counts @ member
                if needs_sides:
                    if symmetric:
                        high = coords[ml_axis] >= midline
                        left_mask = high if self.left_is_high_index else ~high
                    else:
                        left_mask = torch.as_tensor(
                            self.left_of_voxels(coords.detach().cpu().numpy()),
                            dtype=torch.bool,
                            device=where,
                        )
                    flat_left = (near + offsets)[left_mask]
                    left_counts = (
                        torch.bincount(flat_left, minlength=chunk_len * n_ids)
                        .reshape(chunk_len, n_ids)
                        .to(torch.float64)
                    )
                    left_areas = left_counts @ member
                    right_areas = all_areas - left_areas
                    chunk_areas = all_areas.clone()
                    for column, side in enumerate(resolved.sides):
                        if side == LEFT:
                            chunk_areas[:, column] = left_areas[:, column]
                        elif side == RIGHT:
                            chunk_areas[:, column] = right_areas[:, column]
                else:
                    chunk_areas = all_areas
                parts.append((chunk_areas * pixel_mm2).detach().cpu().numpy())
        return np.concatenate(parts, axis=0).reshape(*self.batch_shape, len(resolved.sides))


def _gathered(volume: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """*volume*'s voxels nearest index coordinates *coords* (``(3, ...)``),
    gathered as stored (integer ids keep every bit); 0 off the volume."""
    nearest = np.rint(np.asarray(coords)).astype(np.int64)
    shape = np.asarray(volume.shape).reshape((3,) + (1,) * (nearest.ndim - 1))
    inside = np.all((nearest >= 0) & (nearest < shape), axis=0)
    out = np.zeros(nearest.shape[1:], dtype=volume.dtype)
    out[inside] = volume[nearest[0][inside], nearest[1][inside], nearest[2][inside]]
    return out
