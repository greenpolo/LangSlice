"""An image: pixels on a grid placed in physical space, ITK's ``Image``."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

Order = Literal[0, 1]
"""How an image is read between its pixels: 0 the nearest pixel (labels kept exactly), 1 linear."""


def map_coordinates(
    values: np.ndarray,
    coordinates: np.ndarray | Sequence[np.ndarray],
    *,
    order: int,
    mode: str,
    output: type[np.float32] | None = None,
    prefilter: bool = True,
) -> np.ndarray:
    """SciPy's ``map_coordinates`` of *values* at *coordinates* (one array per axis), typed;
    *output* None keeps the values' type, *prefilter* False reads spline coefficients given."""
    sample: Callable[..., np.ndarray] = importlib.import_module("scipy.ndimage").map_coordinates
    return np.asarray(
        sample(values, coordinates, order=order, mode=mode, output=output, prefilter=prefilter)
    )


@dataclass(frozen=True, eq=False)
class Image:
    """``array`` (numpy order, ``d`` spatial axes first, then any per-pixel components) and
    ``affine``, ``(D + 1, d + 1)`` from a ``d``-axis index to a ``D``-axis physical point.
    ``np.asarray(image)`` gives the pixels."""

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

    def __array__(self, dtype: npt.DTypeLike = None, *, copy: bool | None = None) -> np.ndarray:
        held = np.asarray(self.array, dtype=dtype)
        return held.copy() if copy else held

    @classmethod
    def grid(cls, shape: tuple[int, ...], affine: npt.ArrayLike) -> Image:
        """A grid of *shape* (numpy order) with no pixels of its own."""
        return cls(np.broadcast_to(np.zeros((), dtype=np.uint8), tuple(shape)), np.asarray(affine))

    @classmethod
    def from_spacing(
        cls, array: np.ndarray, spacing: npt.ArrayLike, origin: npt.ArrayLike | None = None
    ) -> Image:
        """An image from ITK's ``spacing`` and ``origin`` (index order; zero origin default)."""
        spaced = np.asarray(spacing, dtype=np.float64)
        shift = np.zeros(spaced.size) if origin is None else np.asarray(origin, np.float64)
        return cls(array, homogeneous(np.diag(spaced), shift))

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
        """``(..., d)``: the index of physical points ``(..., D)``, projected (least squares)
        onto the image when ``D > d``."""
        held = np.asarray(points, dtype=np.float64) - self.affine[:-1, -1]
        linear = self.affine[:-1, :-1]
        square = linear.shape[0] == linear.shape[1]
        undone = np.linalg.inv(linear) if square else np.linalg.pinv(linear)
        return held @ undone.T

    def contains(self, points: npt.ArrayLike) -> np.ndarray:
        """``(...)`` bool: each physical point's index is within the grid's pixels."""
        return inside(self.physical_to_index(points), self.size)

    def values(
        self, index: npt.ArrayLike, *, order: Order = 1, fill: float | None = 0.0
    ) -> np.ndarray:
        """The pixels at a continuous index ``(..., d)``, ``(..., *components)``: *order* 0
        the nearest pixel in its own type, 1 linear in float64; *fill* off the grid (None: the
        nearest edge pixel)."""
        held = np.asarray(index, dtype=np.float64)
        if held.shape[-1:] != (self.dimension,):
            raise ValueError(f"an index of this image is (..., {self.dimension})")
        size = self.size
        if order == 0:
            nearest = [
                np.clip(np.rint(held[..., axis]), 0, n - 1).astype(np.intp)
                for axis, n in enumerate(size)
            ]
            out = np.array(self.array[tuple(nearest[::-1])])
        else:
            rows = [held[..., axis] for axis in range(len(size))][::-1]
            parts = np.asarray(self.array).reshape(*self.shape, -1)
            out = np.stack(
                [
                    map_coordinates(parts[..., k].astype(np.float64), rows, order=1, mode="nearest")
                    for k in range(parts.shape[-1])
                ],
                axis=-1,
            ).reshape(held.shape[:-1] + np.shape(self.array)[self.dimension :])
        if fill is not None:
            out[~inside(held, size)] = fill
        return out

    def values_at(
        self, points: npt.ArrayLike, *, order: Order = 1, fill: float | None = 0.0
    ) -> np.ndarray:
        """:meth:`values` at physical points ``(..., D)``."""
        return self.values(self.physical_to_index(points), order=order, fill=fill)

    def index_grid(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """``(*shape, d)``: every pixel's index, of the first array axis's *start* to *stop*."""
        ranges = [np.arange(n, dtype=np.float64) for n in self.shape]
        ranges[0] = ranges[0][start:stop]
        return np.stack(np.meshgrid(*ranges, indexing="ij")[::-1], axis=-1)


def inside(index: np.ndarray, size: tuple[int, ...]) -> np.ndarray:
    """``(...)`` bool: an index ``(..., d)`` lies within the pixels of a grid of *size*."""
    held = np.ones(index.shape[:-1], dtype=bool)
    for axis, n in enumerate(size):
        held &= (index[..., axis] >= -0.5) & (index[..., axis] < n - 0.5)
    return held


def homogeneous(linear: npt.ArrayLike, shift: npt.ArrayLike) -> np.ndarray:
    """``(m + 1, n + 1)``: the affine ``x -> linear @ x + shift`` on homogeneous points."""
    held = np.asarray(linear, dtype=np.float64)
    matrix = np.zeros((held.shape[0] + 1, held.shape[1] + 1))
    matrix[:-1, :-1] = held
    matrix[:-1, -1] = np.asarray(shift, dtype=np.float64)
    matrix[-1, -1] = 1.0
    return matrix
