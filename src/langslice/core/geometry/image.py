"""An image: pixels on a grid placed in physical space, ITK's ``Image``.

An index runs in ITK's order, the fastest array axis first: a 2-D image's
index is ``(x, y)`` (column, row), the numpy array is ``[row, col]``. The
affine maps an index (pixel centres at whole numbers) to a physical point.
An atlas's physical points are micrometres in the atlas's axis order; a
section's grids are placed on its fit grid's pixels (the one grid every grid
of a section shares before it is calibrated). An image may lie in a space of
more dimensions than its own: an atlas plane is a 2-D image in the 3-D atlas.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, eq=False)
class Image:
    """``array`` (numpy order, trailing axes for a vector or colour per pixel)
    and ``affine``, ``(D + 1, d + 1)`` from a ``d``-axis index to a
    ``D``-axis physical point (``D >= d``); the array has ``d`` spatial axes
    first. The array is held as given, never copied (an atlas's memory map
    stays one)."""

    array: np.ndarray
    affine: np.ndarray

    def __post_init__(self) -> None:
        affine = np.asarray(self.affine, dtype=np.float64)
        rows, cols = affine.shape
        if rows < cols or cols < 2 or not np.array_equal(affine[-1], np.eye(cols)[-1]):
            raise ValueError("an image's affine is (D + 1, d + 1), D >= d, last row [0, ..., 1]")
        if np.ndim(self.array) < cols - 1:
            raise ValueError(f"an image of {cols - 1} axes needs an array of {cols - 1} or more")
        object.__setattr__(self, "affine", affine)

    @classmethod
    def grid(cls, shape: tuple[int, ...], affine: npt.ArrayLike) -> Image:
        """A grid of *shape* (numpy order) with no pixels of its own (a
        zero-strided array): the reference of :func:`resample`, the frame of a
        point."""
        return cls(np.broadcast_to(np.zeros((), dtype=np.uint8), tuple(shape)), np.asarray(affine))

    @classmethod
    def from_spacing(
        cls,
        array: np.ndarray,
        spacing: npt.ArrayLike,
        origin: npt.ArrayLike | None = None,
        direction: npt.ArrayLike | None = None,
    ) -> Image:
        """An image from ITK's ``origin``, ``spacing`` and ``direction``
        (index order; the identity direction and a zero origin by default)."""
        spaced = np.asarray(spacing, dtype=np.float64)
        dims = spaced.size
        turned = np.eye(dims) if direction is None else np.asarray(direction, dtype=np.float64)
        shift = np.zeros(turned.shape[0]) if origin is None else np.asarray(origin, np.float64)
        return cls(array, homogeneous(turned * spaced, shift))

    @property
    def dimension(self) -> int:
        """The index's axes, ``d``."""
        return self.affine.shape[1] - 1

    @property
    def physical_dimension(self) -> int:
        """The physical point's axes, ``D``."""
        return self.affine.shape[0] - 1

    @property
    def shape(self) -> tuple[int, ...]:
        """The spatial axes' lengths in numpy order."""
        return tuple(int(n) for n in np.shape(self.array)[: self.dimension])

    @property
    def size(self) -> tuple[int, ...]:
        """The spatial axes' lengths in index order (``(width, height)``)."""
        return self.shape[::-1]

    @property
    def origin(self) -> np.ndarray:
        """The physical point of index 0."""
        return self.affine[:-1, -1].copy()

    @property
    def spacing(self) -> np.ndarray:
        """The physical length of one step along each index axis."""
        return np.linalg.norm(self.affine[:-1, :-1], axis=0)

    def with_array(self, array: np.ndarray) -> Image:
        """The same grid holding *array*."""
        return Image(array, self.affine)

    def index_to_physical(self, index: npt.ArrayLike) -> np.ndarray:
        """``(..., D)``: the physical points of an index ``(..., d)``."""
        held = np.asarray(index, dtype=np.float64)
        return held @ self.affine[:-1, :-1].T + self.affine[:-1, -1]

    def physical_to_index(self, points: npt.ArrayLike) -> np.ndarray:
        """``(..., d)``: the index of physical points ``(..., D)``; with
        ``D > d`` the index of each point's projection onto the image (least
        squares)."""
        held = np.asarray(points, dtype=np.float64) - self.affine[:-1, -1]
        linear = self.affine[:-1, :-1]
        if linear.shape[0] == linear.shape[1]:
            return np.linalg.solve(linear, held.reshape(-1, linear.shape[0]).T).T.reshape(
                held.shape
            )
        return held @ np.linalg.pinv(linear).T

    def contains(self, points: npt.ArrayLike) -> np.ndarray:
        """``(...)`` bool: each physical point's index lies within the grid's
        pixels (``-0.5 <= i < n - 0.5`` on every axis)."""
        return self.contains_index(self.physical_to_index(points))

    def contains_index(self, index: npt.ArrayLike) -> np.ndarray:
        """``(...)`` bool: :meth:`contains` for an index."""
        held = np.asarray(index, dtype=np.float64)
        size = np.asarray(self.size, dtype=np.float64)
        return np.all((held >= -0.5) & (held < size - 0.5), axis=-1)

    def values(self, index: npt.ArrayLike, *, order: int = 1, fill: Any = 0.0) -> np.ndarray:
        """The pixels at a continuous index ``(..., d)``, ``(..., *components)``.

        *order* 0 is the nearest pixel (``rint``), gathered as stored: label
        ids keep their integer type and every bit; *order* 1 is linear in
        every axis, float64. *fill* is the value off the grid (outside
        ``rint`` in ``[0, n - 1]`` for 0, :meth:`contains_index` for 1); None
        carries the nearest edge pixel on past the edge instead.
        """
        held = np.asarray(index, dtype=np.float64)
        if held.shape[-1:] != (self.dimension,):
            raise ValueError(f"an index of this image is (..., {self.dimension})")
        size = np.asarray(self.size)
        if order == 0:
            nearest = np.rint(held).astype(np.int64)
            inside = np.all((nearest >= 0) & (nearest < size), axis=-1)
            gathered = self.array[_axes(np.clip(nearest, 0, size - 1))]
            if fill is None:
                return np.asarray(gathered)
            out = np.asarray(gathered).copy()
            out[~inside] = fill
            return out
        if order != 1:
            raise ValueError("order is 0 (nearest) or 1 (linear)")
        clamped = np.clip(held, 0.0, size - 1.0)
        low = np.clip(np.floor(clamped), 0, np.maximum(size - 2, 0)).astype(np.int64)
        high = np.minimum(low + 1, size - 1)
        step = clamped - low
        out = np.zeros(held.shape[:-1] + np.shape(self.array)[self.dimension :], dtype=np.float64)
        for corner in product((0, 1), repeat=self.dimension):
            pick = np.where(np.asarray(corner, dtype=bool), high, low)
            weight = np.prod(np.where(np.asarray(corner, dtype=bool), step, 1.0 - step), axis=-1)
            value = np.asarray(self.array[_axes(pick)], dtype=np.float64)
            out += weight.reshape(weight.shape + (1,) * (value.ndim - weight.ndim)) * value
        if fill is not None:
            out[~self.contains_index(held)] = fill
        return out

    def values_at(self, points: npt.ArrayLike, *, order: int = 1, fill: Any = 0.0) -> np.ndarray:
        """:meth:`values` at physical points ``(..., D)``."""
        return self.values(self.physical_to_index(points), order=order, fill=fill)

    def index_grid(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """``(*shape, d)``: every pixel's index, of the first array axis's
        *start* to *stop* only when given."""
        ranges = [np.arange(n, dtype=np.float64) for n in self.shape]
        ranges[0] = ranges[0][start:stop]
        axes = np.meshgrid(*ranges, indexing="ij")
        return np.stack(axes[::-1], axis=-1)


def homogeneous(linear: npt.ArrayLike, shift: npt.ArrayLike) -> np.ndarray:
    """``(m + 1, n + 1)``: the affine ``x -> linear @ x + shift`` on
    homogeneous points."""
    held = np.asarray(linear, dtype=np.float64)
    matrix = np.zeros((held.shape[0] + 1, held.shape[1] + 1))
    matrix[:-1, :-1] = held
    matrix[:-1, -1] = np.asarray(shift, dtype=np.float64)
    matrix[-1, -1] = 1.0
    return matrix


def _axes(index: np.ndarray) -> tuple[np.ndarray, ...]:
    """An index ``(..., d)`` in index order as numpy's axis tuple."""
    return tuple(index[..., axis] for axis in range(index.shape[-1] - 1, -1, -1))
