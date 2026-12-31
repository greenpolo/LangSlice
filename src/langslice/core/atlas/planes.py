"""Atlas planes: where a cut lies in a BrainGlobe atlas, and what the atlas holds there."""

from __future__ import annotations

import functools
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast
from weakref import WeakKeyDictionary

import numpy as np
import numpy.typing as npt
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial.transform import Rotation

from langslice.core.atlas.disk_cache import Allocate, built_volume
from langslice.core.atlas.images import atlas_volume, resolve_image
from langslice.core.space import (
    AtlasSpaceContext,
    Plane,
    atlas_space_context,
    shown_transposed,
    slice_axis_index,
)

if TYPE_CHECKING:
    from langslice.core.atlas.regions import RegionSet

ANNOTATION = "annotation"
SNAP_TOLERANCE_VOXELS = 1e-6
"""How near a voxel plane a flat plane (both angles zero) lies on it: its index along the
normal is then that whole number, so it reads the voxel plane's own values. The tolerance only
absorbs floating point (``0.15 / 0.05`` is not exactly 3): a millionth of a voxel moves a
linear read by a millionth of the step between two voxel planes, below what a float32 holds."""
Order = Literal[0, 1, 3]
_coefficients: WeakKeyDictionary[Any, dict[str, np.ndarray]] = WeakKeyDictionary()


def plane_axes(atlas: Any, plane: Plane = "coronal") -> tuple[int, int, int]:
    """``(normal_axis, row_axis, col_axis)`` of *plane* in atlas array order.

    Row and col are the two non-normal axes in ascending index order, the
    layout :func:`numpy.take` produces.
    """
    normal = slice_axis_index(atlas_space_context(atlas), plane)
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


def left_is_high_index(atlas: Any) -> bool:
    """Whether the atlas's medio-lateral axis runs from the animal's right
    to its left, so the left hemisphere holds the larger indices."""
    context = atlas_space_context(atlas)
    return str(context.space.origin[context.ml_axis_index]) == "r"


def _high_hemisphere(atlas: Any) -> int | None:
    """The ``hemispheres`` label of the half with the larger medio-lateral indices, for an
    atlas whose metadata says it is not symmetric: read along the medio-lateral line through
    the volume's centre, the same for every point. None where the halves split at the
    midline (a symmetric atlas, one without that volume, or one line holds one label)."""
    metadata = getattr(atlas, "metadata", None) or {}
    hemispheres = getattr(atlas, "hemispheres", None)
    if metadata.get("symmetric", True) is not False or hemispheres is None:
        return None
    context = atlas_space_context(atlas)
    axis = context.ml_axis_index
    centre: list[int | slice] = [size // 2 for size in context.shape]
    centre[axis] = slice(None)
    line = np.asarray(np.asarray(hemispheres)[tuple(centre)])
    labels = [int(v) for v in np.unique(line) if v]
    if len(labels) < 2:
        return None
    return max(labels, key=lambda v: float(np.flatnonzero(line == v).mean()))


def left_of_voxels(atlas: Any, coords: np.ndarray) -> np.ndarray:
    """Which atlas voxel index coordinates *coords* (``(3, ...)``) lie in the animal's left
    hemisphere, each point by itself.

    The medio-lateral axis and which of its ends is the left come from the atlas orientation
    through ``brainglobe_space`` (:func:`langslice.core.space.atlas_space_context`). The halves
    split where BrainGlobe splits a symmetric atlas (index ``round(n_ml / 2)`` starts the second
    half); an atlas whose metadata says it is not symmetric is split by its own ``hemispheres``
    volume at the nearest voxel. Which half BrainGlobe's volume numbers as "left" is not used:
    its own docstring and code disagree about it.
    """
    context = atlas_space_context(atlas)
    axis = context.ml_axis_index
    high = np.asarray(coords[axis], dtype=np.float64) >= round(context.shape[axis] / 2) - 0.5
    label = _high_hemisphere(atlas)
    if label is not None:
        index = np.rint(coords).astype(np.intp)
        for k, size in enumerate(context.shape):
            np.clip(index[k], 0, size - 1, out=index[k])
        high = np.asarray(atlas.hemispheres)[index[0], index[1], index[2]] == label
    return high if left_is_high_index(atlas) else ~high


def _spline_coefficients(atlas: Any, name: str) -> np.ndarray:
    """The cubic spline coefficients of the atlas image *name* (``spline_filter`` in
    float32), kept in the atlas disk cache and in memory: filtering a whole volume takes
    seconds, and sampling the coefficients with ``prefilter=False`` gives the same values."""
    try:
        held = _coefficients.setdefault(atlas, {})
    except TypeError:
        held = {}
    if name not in held:

        def build(allocate: Allocate) -> np.ndarray:
            volume = atlas_volume(atlas, name)
            out = allocate(volume.shape, np.float32)
            spline_filter(volume, order=3, mode="constant", output=cast(Any, out))
            return out

        held[name] = built_volume(atlas, f"{name}_spline3", build)
    return held[name]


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
    """One plane in voxel index coordinates: its *centre*, the steps of one native pixel down
    its raw rows and across its raw columns, and whether it lies on a voxel plane."""

    centre: np.ndarray
    step_row: np.ndarray
    step_col: np.ndarray
    on_voxel_plane: bool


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
        position_mm: npt.ArrayLike,
        pitch_deg: npt.ArrayLike = 0.0,
        yaw_deg: npt.ArrayLike = 0.0,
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
        """The atlas's axes and grid (:func:`~langslice.core.space.atlas_space_context`)."""
        return atlas_space_context(self.atlas)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """The shape of the batch of planes: ``()`` for one plane."""
        return tuple(int(n) for n in self.position_mm.shape)

    @property
    def left_is_high_index(self) -> bool:
        """Whether the left hemisphere holds the larger medio-lateral indices
        (:func:`left_is_high_index`)."""
        return left_is_high_index(self.atlas)

    def slice_planes(self) -> tuple[SlicePlane, ...]:
        """Each plane as a :class:`SlicePlane` (position and cutting angles),
        the batch flattened in order."""
        return tuple(SlicePlane(*placement) for placement in self._placements())

    @property
    def grid_shape(self) -> tuple[int, int]:
        """``(rows, columns)`` of a plane's native grid, oriented for display."""
        rows, cols = self._raw_shape()
        return (cols, rows) if shown_transposed(self.plane) else (rows, cols)

    @property
    def px_um(self) -> tuple[float, float]:
        """Micrometres of one native pixel along ``(x, y)``."""
        resolution = self.space.resolution_um
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        down, across = float(resolution[row_axis]), float(resolution[col_axis])
        return (down, across) if shown_transposed(self.plane) else (across, down)

    def _raw_shape(self) -> tuple[int, int]:
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        return self.space.shape[row_axis], self.space.shape[col_axis]

    def _placements(self) -> Iterator[tuple[float, float, float]]:
        for position, pitch, yaw in zip(
            self.position_mm.ravel(), self.pitch_deg.ravel(), self.yaw_deg.ravel(), strict=True
        ):
            yield float(position), float(pitch), float(yaw)

    def _bases(self) -> Iterator[_Basis]:
        """Each plane of the flat batch in voxel index coordinates. A flat plane lies at
        ``position_mm / resolution`` along the normal, snapped onto a voxel plane within
        :data:`SNAP_TOLERANCE_VOXELS`; ``ValueError`` when its nearest voxel plane is outside
        the volume. A tilted plane is not checked: where it leaves the volume it reads zero."""
        normal_axis, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        shape = self.space.shape
        res = np.asarray([r / 1000.0 for r in self.space.resolution_um], dtype=np.float64)
        for position_mm, pitch_deg, yaw_deg in self._placements():
            rotation = build_rotation_matrix(
                pitch_deg, yaw_deg, row_axis=row_axis, col_axis=col_axis
            )
            index = position_mm / res[normal_axis]
            centre = np.zeros(3)
            centre[normal_axis] = index
            flat = not (pitch_deg or yaw_deg)
            if flat:
                nearest = round(index)
                if nearest < 0 or nearest >= shape[normal_axis]:
                    raise ValueError(
                        f"Position {position_mm:.3f}mm (plane={self.plane}) maps to index "
                        f"{nearest}, out of range [0, {shape[normal_axis] - 1}]. Valid range for "
                        f"'{getattr(self.atlas, 'atlas_name', 'atlas')}': 0.0mm to "
                        f"{(shape[normal_axis] - 1) * res[normal_axis]:.3f}mm"
                    )
                if abs(index - nearest) <= SNAP_TOLERANCE_VOXELS:
                    centre[normal_axis] = float(nearest)
            centre[row_axis] = (shape[row_axis] - 1) / 2.0
            centre[col_axis] = (shape[col_axis] - 1) / 2.0
            yield _Basis(
                centre,
                rotation[:, row_axis] * res[row_axis] / res,
                rotation[:, col_axis] * res[col_axis] / res,
                flat and float(centre[normal_axis]).is_integer(),
            )

    def _batched(self, per_plane: list[np.ndarray]) -> np.ndarray:
        return np.stack(per_plane).reshape(*self.batch_shape, *per_plane[0].shape)

    def _grid_coords(self, basis: _Basis) -> np.ndarray:
        """``(3, rows, columns)`` voxel index of every pixel of the native grid."""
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

    def _point_coords(self, basis: _Basis, xy: np.ndarray) -> np.ndarray:
        """``(3, ...)`` voxel index of native pixels *xy* (``(..., 2)``)."""
        height, width = self._raw_shape()
        down, across = (
            (xy[..., 0], xy[..., 1]) if shown_transposed(self.plane) else (xy[..., 1], xy[..., 0])
        )
        rows = down - (height - 1) / 2.0
        cols = across - (width - 1) / 2.0
        return np.stack(
            [
                basis.centre[axis] + rows * basis.step_row[axis] + cols * basis.step_col[axis]
                for axis in range(3)
            ]
        )

    def _coords(self, xy: npt.ArrayLike | None) -> Iterator[tuple[_Basis, np.ndarray]]:
        """Each plane of the flat batch, and the voxel index of every native pixel (*xy*
        None) or of the pixels *xy* on it."""
        points = None if xy is None else np.asarray(xy, dtype=np.float64)
        if points is not None and (not points.shape or points.shape[-1] != 2):
            raise ValueError("xy is (..., 2) native pixels [x, y]")
        for basis in self._bases():
            if points is None:
                yield basis, self._grid_coords(basis)
            else:
                yield basis, self._point_coords(basis, points)

    def pixel_to_index(self) -> np.ndarray:
        """``(*batch, 3, 3)``: a native pixel ``[x, y, 1]`` to its atlas voxel index (three
        axes, atlas array order, voxel centres at whole numbers). ``ValueError`` for a flat
        plane outside the volume."""
        height, width = self._raw_shape()
        maps = []
        for basis in self._bases():
            origin = (
                basis.centre
                - (height - 1) / 2.0 * basis.step_row
                - (width - 1) / 2.0 * basis.step_col
            )
            down, across = basis.step_row, basis.step_col
            if shown_transposed(self.plane):
                down, across = across, down
            maps.append(np.column_stack([across, down, origin]))
        return self._batched(maps)

    def pixel_to_um(self) -> np.ndarray:
        """``(*batch, 3, 3)``: a native pixel ``[x, y, 1]`` to its point in atlas
        micrometres, the atlas's axis order, voxel ``i``'s centre at ``i * resolution``."""
        resolution = np.asarray(self.space.resolution_um, dtype=np.float64)
        return np.diag(resolution) @ self.pixel_to_index()

    def index_grid(self) -> np.ndarray:
        """``(*batch, 3, rows, columns)``: the atlas voxel index of every pixel
        of the native grid. Use it to read any volume registered with the
        atlas but stored on its own grid at the same points."""
        return self._batched([coords for _basis, coords in self._coords(None)])

    def points_um(self, xy: npt.ArrayLike) -> np.ndarray:
        """Native pixels *xy* (``(..., 2)``, the same on every plane) in atlas
        micrometres, ``(*batch, ..., 3)``."""
        resolution = np.asarray(self.space.resolution_um, dtype=np.float64)
        index = self._batched([coords for _basis, coords in self._coords(xy)])
        return np.moveaxis(index, len(self.batch_shape), -1) * resolution

    def onto_plane(self, points_um: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """One plane: atlas-micrometre points ``(..., 3)`` (the atlas's axis
        order) as the native pixel ``(x, y)`` each lies over, ``(..., 2)``,
        and how far each lies off the plane along its normal, um ``(...)``.
        ``ValueError`` for a batch of planes."""
        maps = self.pixel_to_um().reshape(-1, 3, 3)
        if len(maps) != 1:
            raise ValueError("onto_plane takes one plane")
        span = maps[0][:, :2]
        normal = np.cross(span[:, 0], span[:, 1])
        normal /= np.linalg.norm(normal)
        offset = np.asarray(points_um, dtype=np.float64) - maps[0][:, 2]
        return offset @ np.linalg.pinv(span).T, offset @ normal

    def sample(
        self,
        what: str | np.ndarray = "template",
        xy: npt.ArrayLike | None = None,
        *,
        order: Order = 1,
    ) -> np.ndarray:
        """What the atlas holds on the planes: ``(*batch, rows, columns)`` for every pixel of the
        native grid (*xy* None), ``(*batch, ...)`` at native pixels *xy* ``[x, y]``
        (``(..., 2)``, the same points on every plane).

        *what* is ``annotation`` (the region ids, exact, by nearest voxel; *order* is not read),
        an image name of the atlas (``template``, an additional reference, or ``nissl`` for its
        Nissl image where it has one, else its template; float32), or a volume of your own of
        the atlas grid's shape (integers keep their type by nearest voxel at *order* 0; else
        float32). *order* 0 is the nearest voxel, 1 linear, 3 a cubic spline; the native grid
        of a plane on a voxel plane is that plane's voxels at every order. Outside the volume
        reads zero.
        ``ValueError`` for an image the atlas does not have, a volume of another shape, or a
        flat plane outside the volume.
        """
        output: type[np.float32] | None = np.float32
        spline: str | None = None
        if isinstance(what, str) and what == ANNOTATION:
            volume, order, output = np.asarray(self.atlas.annotation), 0, None
        elif isinstance(what, str):
            name = resolve_image(self.atlas, what)
            volume, spline = atlas_volume(self.atlas, name), name if order == 3 else None
        else:
            volume = np.asarray(what)
            if volume.shape != tuple(self.space.shape):
                raise ValueError(f"a volume is the atlas's shape {tuple(self.space.shape)}")
            if order == 0 and volume.dtype.kind in "biu":
                output = None
        sampled = []
        for basis, coords in self._coords(xy):
            held, read = volume, min(order, 1) if basis.on_voxel_plane and xy is None else order
            if spline is not None and read == 3:
                held = _spline_coefficients(self.atlas, spline)
            sampled.append(
                map_coordinates(
                    held,
                    coords,
                    output=output,
                    order=read,
                    mode="constant",
                    cval=0.0,
                    prefilter=held is volume,
                )
            )
        return self._batched(sampled)

    def mask(
        self, regions: RegionSet | str | Iterable[str | int], xy: npt.ArrayLike | None = None
    ) -> np.ndarray:
        """``(*batch, *grid_or_points)`` bool: the pixels any entry of *regions* (a
        :class:`~langslice.core.atlas.regions.RegionSet` or names) covers, each entry's
        hemisphere applied; *xy* as :meth:`sample` takes it. ``ValueError`` for a half of
        a picture (a plane alone has no picture)."""
        from langslice.core.atlas.regions import PlaneSides, RegionSet, is_shown

        chosen = regions if isinstance(regions, RegionSet) else RegionSet.of(self.atlas, regions)
        if any(is_shown(side) for side in chosen.sides):
            raise ValueError(
                "a side of the picture needs a placed section; on a plane alone name "
                "a hemisphere (left or right)"
            )
        labels = self.sample(ANNOTATION, xy)
        sides = PlaneSides(self.left_hemisphere(xy)) if any(chosen.sides) else None
        return chosen.mask(labels, sides)

    def left_hemisphere(self, xy: npt.ArrayLike | None = None) -> np.ndarray:
        """Which points lie in the animal's left hemisphere (:func:`left_of_voxels`):
        ``(*batch, rows, columns)`` bool for the native grid, ``(*batch, ...)`` for native
        pixels *xy* (as :meth:`sample` takes them)."""
        return self._batched(
            [left_of_voxels(self.atlas, coords) for _basis, coords in self._coords(xy)]
        )
