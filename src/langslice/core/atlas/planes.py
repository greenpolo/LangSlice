"""Atlas planes: where a cut lies in a BrainGlobe atlas, and what the atlas holds there."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
import numpy.typing as npt
from scipy.spatial import transform

from langslice.core.atlas.atlas import BrainAtlas
from langslice.core.geometry.image import map_coordinates
from langslice.core.space import Plane, shown_transposed, slice_axis_index

if TYPE_CHECKING:
    from langslice.core.atlas.regions import RegionSet

ANNOTATION = "annotation"
SNAP_TOLERANCE_VOXELS = 1e-6
"""How near a voxel plane a flat plane must lie to read it: this absorbs floating point only
(``0.15 / 0.05`` is not exactly 3)."""
Order = Literal[0, 1, 3]


class _Rotation(Protocol):
    def as_matrix(self) -> np.ndarray: ...


from_euler: Callable[..., _Rotation] = vars(transform)["Rotation"].from_euler
"""SciPy's ``Rotation.from_euler``, typed (SciPy's compiled ``Rotation`` has no types)."""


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
    turn = from_euler(letters, [pitch_deg, yaw_deg], degrees=True)
    return np.asarray(turn.as_matrix(), dtype=np.float64)


def left_is_high_index(atlas: BrainAtlas) -> bool:
    """Whether the left hemisphere holds the larger medio-lateral indices."""
    return atlas.space.orientation[atlas.space.ml_axis_index] == "r"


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
    """Which voxel index coordinates *coords* ``(3, ...)`` lie in the animal's left hemisphere:
    a symmetric atlas splits where BrainGlobe does (index ``round(n_ml / 2)``), another by its
    ``hemispheres`` at the nearest voxel; which end is left comes from the orientation."""
    axis = atlas.space.ml_axis_index
    high = np.asarray(coords[axis], dtype=np.float64) >= round(atlas.shape[axis] / 2) - 0.5
    label = _high_hemisphere(atlas)
    if label is not None:
        index = np.rint(coords).astype(np.intp)
        for k, size in enumerate(atlas.shape):
            np.clip(index[k], 0, size - 1, out=index[k])
        high = atlas.hemispheres[index[0], index[1], index[2]] == label
    return high if left_is_high_index(atlas) else ~high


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
        (height, width), (x_um, y_um) = self.grid_shape, self.px_um
        where = f"{self.position_mm.size} planes {self.batch_shape}"
        if not self.batch_shape:
            angles = f"pitch {float(self.pitch_deg):g} yaw {float(self.yaw_deg):g}"
            where = f"{float(self.position_mm):.3f} mm {angles}"
        return (
            f"AtlasPlanes({self.atlas.atlas_name} {self.plane}: {where}; grid {height} x {width} "
            f"px (rows x columns) at {y_um:g} x {x_um:g} um)"
        )

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """The shape of the batch of planes: ``()`` for one plane."""
        return tuple(int(n) for n in self.position_mm.shape)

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

    def _bases(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(centre, step_row, step_col, on_voxel_plane)`` of the flat batch: each plane's centre
        and a native pixel's steps down its raw rows and across its raw columns ``(n, 3)`` in
        voxel indices, a flat one snapped onto its voxel plane within
        :data:`SNAP_TOLERANCE_VOXELS` (``ValueError`` when that is outside the volume)."""
        normal, row, col = plane_axes(self.atlas, self.plane)
        shape = self.atlas.shape
        res = np.asarray([r / 1000.0 for r in self.atlas.resolution], dtype=np.float64)
        pitch, yaw = self.pitch_deg.ravel(), self.yaw_deg.ravel()
        turns = [
            build_rotation_matrix(p, y, row_axis=row, col_axis=col)
            for p, y in zip(pitch, yaw, strict=True)
        ]
        rotation = np.stack(turns).reshape(-1, 3, 3)
        index = self.position_mm.ravel() / res[normal]
        flat, nearest = (pitch == 0) & (yaw == 0), np.rint(index)
        outside = flat & ((nearest < 0) | (nearest >= shape[normal]))
        if outside.any():
            last = (shape[normal] - 1) * res[normal]
            raise ValueError(
                f"Position {self.position_mm.ravel()[outside][0]:.3f} mm is outside "
                f"{self.atlas.atlas_name}'s {self.plane} planes, 0.0 to {last:.3f} mm"
            )
        centre = np.zeros((index.size, 3))
        centre[:, normal] = np.where(
            flat & (np.abs(index - nearest) <= SNAP_TOLERANCE_VOXELS), nearest, index
        )
        centre[:, row], centre[:, col] = (shape[row] - 1) / 2.0, (shape[col] - 1) / 2.0
        step_row = rotation[:, :, row] * res[row] / res
        step_col = rotation[:, :, col] * res[col] / res
        return centre, step_row, step_col, flat & (centre[:, normal] % 1 == 0)

    def _raw_shape(self) -> tuple[int, int]:
        _normal, row_axis, col_axis = plane_axes(self.atlas, self.plane)
        return self.atlas.shape[row_axis], self.atlas.shape[col_axis]

    def _coords(self, xy: npt.ArrayLike | None) -> Iterator[tuple[bool, np.ndarray]]:
        """Each plane's ``(3, ...)`` voxel index of native pixels *xy* ``(..., 2)`` (every pixel
        of the native grid when None), and whether the plane lies on a voxel plane."""
        if xy is None:
            rows, cols = self.grid_shape
            down, across = np.mgrid[0:rows, 0:cols].astype(np.float64)
            points = np.stack([across, down], axis=-1)
        else:
            points = np.asarray(xy, dtype=np.float64)
            if not points.shape or points.shape[-1] != 2:
                raise ValueError("xy is (..., 2) native pixels [x, y]")
        (height, width), transposed = self._raw_shape(), shown_transposed(self.plane)
        rows = points[..., 0 if transposed else 1] - (height - 1) / 2.0
        cols = points[..., 1 if transposed else 0] - (width - 1) / 2.0
        centre, step_row, step_col, on_voxel_plane = self._bases()
        for k in range(len(centre)):
            coords = [
                centre[k, a] + rows * step_row[k, a] + cols * step_col[k, a] for a in range(3)
            ]
            yield bool(on_voxel_plane[k]), np.stack(coords)

    def _batched(self, per_plane: list[np.ndarray]) -> np.ndarray:
        return np.stack(per_plane).reshape(*self.batch_shape, *per_plane[0].shape)

    def pixel_to_index(self) -> np.ndarray:
        """``(*batch, 3, 3)``: a native pixel ``[x, y, 1]`` to its voxel index (atlas array order,
        voxel centres at whole numbers). ``ValueError`` for a flat plane outside the volume."""
        height, width = self._raw_shape()
        centre, down, across, _ = self._bases()
        origin = centre - (height - 1) / 2.0 * down - (width - 1) / 2.0 * across
        if shown_transposed(self.plane):
            down, across = across, down
        return np.stack([across, down, origin], axis=-1).reshape(*self.batch_shape, 3, 3)

    def pixel_to_um(self) -> np.ndarray:
        """``(*batch, 3, 3)``: a native pixel ``[x, y, 1]`` to atlas micrometres (atlas axis
        order, voxel ``i``'s centre at ``i * resolution``)."""
        return np.diag(np.asarray(self.atlas.resolution)) @ self.pixel_to_index()

    def index_grid(self) -> np.ndarray:
        """``(*batch, 3, rows, columns)``: the voxel index of every pixel of the native grid."""
        return self._batched([coords for _flat, coords in self._coords(None)])

    def points_um(self, xy: npt.ArrayLike) -> np.ndarray:
        """Native pixels *xy* ``(..., 2)`` in atlas micrometres, ``(*batch, ..., 3)``."""
        index = self._batched([coords for _flat, coords in self._coords(xy)])
        return np.moveaxis(index, len(self.batch_shape), -1) * np.asarray(self.atlas.resolution)

    def onto_plane(self, points_um: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """One plane: atlas-micrometre points ``(..., 3)`` as the native pixel ``(x, y)`` each
        lies over and its distance off the plane in um. ``ValueError`` for a batch."""
        maps = self.pixel_to_um().reshape(-1, 3, 3)
        if len(maps) != 1:
            raise ValueError("onto_plane takes one plane")
        span: np.ndarray = maps[0][:, :2]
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
        """What the atlas holds on the planes: ``(*batch, rows, columns)`` on the native grid,
        ``(*batch, ...)`` at native pixels *xy* ``(..., 2)``. *what* is ``annotation`` (ids, by
        nearest voxel), an atlas image (float32), or a volume on the atlas grid (integers keep
        their type at *order* 0). *order* 0 is the nearest voxel, 1 linear, 3 a cubic spline; a
        plane on a voxel plane reads its voxels; outside reads 0. ``ValueError`` for an unknown
        image, a volume of another shape, or a flat plane outside the volume."""
        output: type[np.float32] | None = np.float32
        spline: str | None = None
        if isinstance(what, str) and what == ANNOTATION:
            volume, order, output = self.atlas.annotation, 0, None
        elif isinstance(what, str):
            spline = self.atlas.image_name(what)
            volume = self.atlas.image(spline)
        else:
            volume = np.asarray(what)
            if volume.shape != self.atlas.shape:
                raise ValueError(f"a volume is the atlas's shape {self.atlas.shape}")
            if order == 0 and volume.dtype.kind in "biu":
                output = None
        sampled: list[np.ndarray] = []
        for on_voxel_plane, coords in self._coords(xy):
            read = min(order, 1) if on_voxel_plane and xy is None else order
            held = volume if spline is None or read != 3 else self.atlas.spline(spline)
            sampled.append(
                map_coordinates(
                    held,
                    coords,
                    output=output,
                    order=read,
                    mode="constant",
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
            [left_of_voxels(self.atlas, coords) for _flat, coords in self._coords(xy)]
        )
