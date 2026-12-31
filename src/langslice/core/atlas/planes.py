"""Atlas planes: where a cut lies in a BrainGlobe atlas, and what the atlas holds there."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial.transform import Rotation

from langslice.core.atlas.atlas import BrainAtlas, atlas_volume, resolve_image
from langslice.core.space import AtlasSpaceContext, Plane, shown_transposed, slice_axis_index

if TYPE_CHECKING:
    from langslice.core.atlas.regions import RegionSet

ANNOTATION = "annotation"
SNAP_TOLERANCE_VOXELS = 1e-6
"""How near a voxel plane a flat plane must lie to read it: this absorbs floating point only
(``0.15 / 0.05`` is not exactly 3)."""
Order = Literal[0, 1, 3]


def plane_axes(atlas: BrainAtlas, plane: Plane = "coronal") -> tuple[int, int, int]:
    """``(normal_axis, row_axis, col_axis)`` of *plane* in atlas array order, the two in-plane
    axes ascending (the layout :func:`numpy.take` gives)."""
    normal = slice_axis_index(atlas.space, plane)
    row, col = (a for a in range(3) if a != normal)
    return normal, row, col


def build_rotation_matrix(
    pitch_deg: float, yaw_deg: float, *, row_axis: int, col_axis: int
) -> np.ndarray:
    """3x3 rotation ``R_yaw @ R_pitch``: *pitch_deg* about *col_axis*, then *yaw_deg* about
    *row_axis* (atlas array axes)."""
    letters = "".join("xyz"[axis] for axis in (col_axis, row_axis))
    return np.asarray(
        Rotation.from_euler(letters, [pitch_deg, yaw_deg], degrees=True).as_matrix(),
        dtype=np.float64,
    )


def left_is_high_index(atlas: BrainAtlas) -> bool:
    """Whether the left hemisphere holds the larger medio-lateral indices."""
    return str(atlas.space.space.origin[atlas.space.ml_axis_index]) == "r"


def _high_hemisphere(atlas: BrainAtlas) -> int | None:
    """The ``hemispheres`` label of the half with the larger medio-lateral indices along the
    line through the volume's centre, for an atlas that is not symmetric; else None."""
    if atlas.facts.symmetric:
        return None
    centre: list[int | slice] = [size // 2 for size in atlas.shape]
    centre[atlas.space.ml_axis_index] = slice(None)
    line = np.asarray(atlas.hemispheres[tuple(centre)])
    labels = [int(v) for v in np.unique(line) if v]
    if len(labels) < 2:
        return None
    return max(labels, key=lambda v: float(np.flatnonzero(line == v).mean()))


def left_of_voxels(atlas: BrainAtlas, coords: np.ndarray) -> np.ndarray:
    """Which voxel index coordinates *coords* ``(3, ...)`` lie in the animal's left hemisphere.

    The halves split where BrainGlobe splits a symmetric atlas (index ``round(n_ml / 2)`` starts
    the second); an atlas that is not symmetric is split by its ``hemispheres`` volume at the
    nearest voxel. Which end is left comes from the orientation, never from the volume's labels.
    """
    axis = atlas.space.ml_axis_index
    high = np.asarray(coords[axis], dtype=np.float64) >= round(atlas.shape[axis] / 2) - 0.5
    label = _high_hemisphere(atlas)
    if label is not None:
        index = np.rint(coords).astype(np.intp)
        for k, size in enumerate(atlas.shape):
            np.clip(index[k], 0, size - 1, out=index[k])
        high = atlas.hemispheres[index[0], index[1], index[2]] == label
    return high if left_is_high_index(atlas) else ~high


def _spline_coefficients(atlas: BrainAtlas, name: str) -> np.ndarray:
    """The cubic spline coefficients of the image *name*, kept in the atlas cache."""
    prefilter: Callable[..., np.ndarray] = spline_filter
    return atlas.volume(
        f"{name}_spline3",
        lambda: prefilter(atlas_volume(atlas, name), order=3, mode="constant", output=np.float32),
    )


@dataclass(frozen=True)
class SlicePlane:
    """One plane as a section is cut: *position_mm* along the job's slicing axis and the
    cutting angles *pitch_deg* and *yaw_deg*."""

    position_mm: float
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0

    def on(self, atlas: BrainAtlas, plane: Plane) -> AtlasPlanes:
        """This plane through *atlas* cut along *plane*."""
        return AtlasPlanes.at(atlas, plane, self.position_mm, self.pitch_deg, self.yaw_deg)

    @property
    def angles(self) -> tuple[float, float]:
        """``(pitch_deg, yaw_deg)``."""
        return float(self.pitch_deg), float(self.yaw_deg)


@dataclass(frozen=True)
class _Basis:
    """One plane in voxel index coordinates: its *centre*, the steps of one native pixel down its
    raw rows and across its raw columns, and whether it lies on a voxel plane."""

    centre: np.ndarray
    step_row: np.ndarray
    step_col: np.ndarray
    on_voxel_plane: bool


@dataclass(frozen=True, eq=False)
class AtlasPlanes:
    """Planes through an atlas cut along *plane*, made by :meth:`at`: *position_mm* (along the
    slicing axis, where each crosses the volume's in-plane centre), *pitch_deg* and *yaw_deg* are
    arrays of one shape, :attr:`batch_shape` (``()`` for one plane), which leads every result."""

    atlas: BrainAtlas
    plane: Plane
    position_mm: np.ndarray
    pitch_deg: np.ndarray
    yaw_deg: np.ndarray

    @classmethod
    def at(
        cls,
        atlas: BrainAtlas,
        plane: Plane,
        position_mm: npt.ArrayLike,
        pitch_deg: npt.ArrayLike = 0.0,
        yaw_deg: npt.ArrayLike = 0.0,
    ) -> AtlasPlanes:
        """Planes at numbers (one plane) or arrays broadcast together (many); ``ValueError``
        for a value that is not finite."""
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
        if self.batch_shape:
            where = f"{int(np.prod(self.batch_shape))} planes {self.batch_shape}"
        else:
            where = (
                f"{float(self.position_mm):.3f} mm pitch {float(self.pitch_deg):g} "
                f"yaw {float(self.yaw_deg):g}"
            )
        return (
            f"AtlasPlanes({self.atlas.atlas_name} {self.plane}: {where}; grid {height} x {width} "
            f"px (rows x columns) at {y_um:g} x {x_um:g} um)"
        )

    @property
    def space(self) -> AtlasSpaceContext:
        """The atlas's axes and grid."""
        return self.atlas.space

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """The shape of the batch of planes: ``()`` for one plane."""
        return tuple(int(n) for n in self.position_mm.shape)

    @property
    def left_is_high_index(self) -> bool:
        """Whether the left hemisphere holds the larger medio-lateral indices."""
        return left_is_high_index(self.atlas)

    def slice_planes(self) -> tuple[SlicePlane, ...]:
        """Each plane as a :class:`SlicePlane`, the batch flattened in order."""
        return tuple(SlicePlane(*placement) for placement in self._placements())

    @property
    def grid_shape(self) -> tuple[int, int]:
        """``(rows, columns)`` of a plane's native grid, oriented for display."""
        rows, cols = self._raw_shape()
        return (cols, rows) if shown_transposed(self.plane) else (rows, cols)

    @property
    def px_um(self) -> tuple[float, float]:
        """Micrometres of one native pixel along ``(x, y)``."""
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        down, across = self.atlas.resolution[row_axis], self.atlas.resolution[col_axis]
        return (down, across) if shown_transposed(self.plane) else (across, down)

    def _raw_shape(self) -> tuple[int, int]:
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        return self.atlas.shape[row_axis], self.atlas.shape[col_axis]

    def _placements(self) -> Iterator[tuple[float, float, float]]:
        for position, pitch, yaw in zip(
            self.position_mm.ravel(), self.pitch_deg.ravel(), self.yaw_deg.ravel(), strict=True
        ):
            yield float(position), float(pitch), float(yaw)

    def _bases(self) -> Iterator[_Basis]:
        """Each plane of the flat batch in voxel index coordinates. A flat plane lies at
        ``position_mm / resolution`` along the normal, snapped onto a voxel plane within
        :data:`SNAP_TOLERANCE_VOXELS`; ``ValueError`` when its nearest voxel plane is outside the
        volume. A tilted plane reads zero where it leaves the volume."""
        normal_axis, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        shape = self.atlas.shape
        res = np.asarray([r / 1000.0 for r in self.atlas.resolution], dtype=np.float64)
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
                        f"'{self.atlas.atlas_name}': 0.0mm to "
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

    def _coords(self, xy: npt.ArrayLike | None) -> Iterator[tuple[_Basis, np.ndarray]]:
        """Each plane of the flat batch with the ``(3, ...)`` voxel index of native pixels *xy*
        ``(..., 2)``, or of every pixel of the native grid (*xy* None)."""
        if xy is None:
            rows, cols = self.grid_shape
            down, across = np.mgrid[0:rows, 0:cols].astype(np.float64)
            points = np.stack([across, down], axis=-1)
        else:
            points = np.asarray(xy, dtype=np.float64)
            if not points.shape or points.shape[-1] != 2:
                raise ValueError("xy is (..., 2) native pixels [x, y]")
        height, width = self._raw_shape()
        x, y = points[..., 0], points[..., 1]
        rows = (x if shown_transposed(self.plane) else y) - (height - 1) / 2.0
        cols = (y if shown_transposed(self.plane) else x) - (width - 1) / 2.0
        for basis in self._bases():
            coords = [
                basis.centre[axis] + rows * basis.step_row[axis] + cols * basis.step_col[axis]
                for axis in range(3)
            ]
            yield basis, np.stack(coords)

    def pixel_to_index(self) -> np.ndarray:
        """``(*batch, 3, 3)``: a native pixel ``[x, y, 1]`` to its voxel index (atlas array order,
        voxel centres at whole numbers). ``ValueError`` for a flat plane outside the volume."""
        height, width = self._raw_shape()
        maps: list[np.ndarray] = []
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
        """``(*batch, 3, 3)``: a native pixel ``[x, y, 1]`` to atlas micrometres (atlas axis
        order, voxel ``i``'s centre at ``i * resolution``)."""
        return np.diag(np.asarray(self.atlas.resolution)) @ self.pixel_to_index()

    def index_grid(self) -> np.ndarray:
        """``(*batch, 3, rows, columns)``: the voxel index of every pixel of the native grid."""
        return self._batched([coords for _basis, coords in self._coords(None)])

    def points_um(self, xy: npt.ArrayLike) -> np.ndarray:
        """Native pixels *xy* ``(..., 2)`` in atlas micrometres, ``(*batch, ..., 3)``."""
        index = self._batched([coords for _basis, coords in self._coords(xy)])
        return np.moveaxis(index, len(self.batch_shape), -1) * np.asarray(self.atlas.resolution)

    def onto_plane(self, points_um: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """One plane: atlas-micrometre points ``(..., 3)`` as the native pixel ``(x, y)`` each
        lies over and its distance off the plane in um. ``ValueError`` for a batch."""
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
        """What the atlas holds on the planes: ``(*batch, rows, columns)`` on the native grid
        (*xy* None), ``(*batch, ...)`` at native pixels *xy* ``(..., 2)`` ``[x, y]``.

        *what* is ``annotation`` (region ids by nearest voxel), an atlas image (``template``, a
        reference, ``nissl``; float32), or a volume of the atlas grid's shape (integers keep their
        type at *order* 0; else float32). *order* 0 is the nearest voxel, 1 linear, 3 a cubic
        spline; a plane on a voxel plane reads that plane's voxels. Outside the volume reads 0.
        ``ValueError`` for an unknown image, a volume of another shape, a flat plane outside.
        """
        output: type[np.float32] | None = np.float32
        spline: str | None = None
        if isinstance(what, str) and what == ANNOTATION:
            volume, order, output = self.atlas.annotation, 0, None
        elif isinstance(what, str):
            name = resolve_image(self.atlas, what)
            volume, spline = atlas_volume(self.atlas, name), name if order == 3 else None
        else:
            volume = np.asarray(what)
            if volume.shape != self.atlas.shape:
                raise ValueError(f"a volume is the atlas's shape {self.atlas.shape}")
            if order == 0 and volume.dtype.kind in "biu":
                output = None
        sampled: list[np.ndarray] = []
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
        """Bool, shaped as :meth:`sample`: the pixels any entry of *regions* covers, each entry's
        hemisphere applied. ``ValueError`` for a half of a picture (a plane has no picture)."""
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
        """Bool, shaped as :meth:`sample`: which points lie in the animal's left hemisphere."""
        return self._batched(
            [left_of_voxels(self.atlas, coords) for _basis, coords in self._coords(xy)]
        )
