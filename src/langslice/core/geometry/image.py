"""An image: pixels on a grid placed in physical space, ITK's ``Image``."""

from __future__ import annotations

import functools
import math
import operator
from dataclasses import dataclass
from itertools import product
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from numpy.lib.mixins import NDArrayOperatorsMixin

Order = Literal[0, 1]
"""How an image is read between its pixels: 0 the nearest pixel (labels kept exactly), 1 linear."""


@dataclass(frozen=True)
class InsideTest:
    """How :meth:`Image.contains` avoids solving for every point's index.

    The index of a point is estimated with the inverse of the linear part, whose error is a few
    units of the last place times the linear part's condition number (at most *max_condition*,
    else every point is solved for). A point whose estimate lies further than *slack* (times
    the largest index the points can reach) from every edge of the grid is on the same side of
    them as the solved index, which is the same number to within that error; the other points
    are solved for, *solved_at_once* at a time, so that each solve stays a small one.
    """

    slack: float = 1e-9
    max_condition: float = 1e3
    solved_at_once: int = 8192


INSIDE_TEST = InsideTest()


@dataclass(frozen=True, eq=False)
class Image(NDArrayOperatorsMixin):
    """``array`` (numpy order, trailing axes for a vector or colour per pixel) and
    ``affine``, ``(D + 1, d + 1)`` from a ``d``-axis index to a ``D``-axis
    physical point (``D >= d``); the array has ``d`` spatial axes first. The
    array is held as given, never copied.

    It is used as its pixels wherever an array is: ``np.asarray(image)``, ``image[y, x]``,
    ``image < 5``, ``image * 2`` and every numpy function give plain arrays, without the
    affine (a result's pixels need not sit on this grid). ``with_array`` puts pixels back on
    the grid. Against a string (an option name such as ``"fixed"``) it compares as an object,
    never equal.
    """

    array: np.ndarray
    affine: np.ndarray

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> Any:
        if isinstance(other, str):
            return False
        return np.equal(self.array, _plain(other))

    def __ne__(self, other: object) -> Any:
        if isinstance(other, str):
            return True
        return np.not_equal(self.array, _plain(other))

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        held = np.asarray(self.array, dtype=dtype)
        return held.copy() if copy else held

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if "out" in kwargs:
            kwargs["out"] = _plain(kwargs["out"])
        return getattr(ufunc, method)(*_plain(inputs), **kwargs)

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        return func(*_plain(args), **_plain(kwargs))

    def __getitem__(self, key: Any) -> Any:
        return np.asarray(self.array)[key]

    @property
    def dtype(self) -> np.dtype:
        """The pixels' numpy type."""
        return np.asarray(self.array).dtype

    @property
    def ndim(self) -> int:
        """The array's axes, spatial and per pixel."""
        return int(np.ndim(self.array))

    def __post_init__(self) -> None:
        affine = np.asarray(self.affine, dtype=np.float64)
        rows, cols = affine.shape
        if rows < cols or cols < 2 or not np.array_equal(affine[-1], np.eye(cols)[-1]):
            raise ValueError("an image's affine is (D + 1, d + 1), D >= d, last row [0, ..., 1]")
        if np.ndim(self.array) < cols - 1:
            raise ValueError(f"an image of {cols - 1} axes needs an array of {cols - 1} or more")
        object.__setattr__(self, "affine", affine)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle a grid (one value repeated, as :meth:`grid` makes it) as its shape and value:
        pickle copies a zero-strided array out in full, which for an atlas volume's grid is
        tens of megabytes sent to every worker process."""
        array = self.array
        if array.size > 1 and not any(array.strides):
            value = np.array(array.reshape(-1)[0], dtype=array.dtype)
            return (_repeated, (type(self), array.shape, value, self.affine))
        return (type(self), (array, self.affine))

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
        return self._index_of(np.asarray(points, dtype=np.float64) - self.affine[:-1, -1])

    def _index_of(self, held: np.ndarray) -> np.ndarray:
        """:meth:`physical_to_index` of points already taken from the origin."""
        linear = self.affine[:-1, :-1]
        if linear.shape[0] == linear.shape[1]:
            if np.array_equal(linear, np.eye(linear.shape[0])):
                return held
            return np.linalg.solve(linear, held.reshape(-1, linear.shape[0]).T).T.reshape(
                held.shape
            )
        return held @ np.linalg.pinv(linear).T

    @functools.cached_property
    def _estimating_inverse(self) -> np.ndarray | None:
        """The inverse of the linear part when it is square and conditioned well enough for
        :meth:`contains` to estimate an index with it (:class:`InsideTest`), else None."""
        linear = self.affine[:-1, :-1]
        if linear.shape[0] != linear.shape[1]:
            return None
        try:
            if np.linalg.cond(linear) > INSIDE_TEST.max_condition:
                return None
            return np.linalg.inv(linear)
        except np.linalg.LinAlgError:
            return None

    def contains(self, points: npt.ArrayLike) -> np.ndarray:
        """``(...)`` bool: each physical point's index lies within the grid's
        pixels (``-0.5 <= i < n - 0.5`` on every axis), as :meth:`contains_index` of
        :meth:`physical_to_index` says: a point whose index an estimate puts clear of every
        edge is decided by the estimate, and only the others are solved for
        (:class:`InsideTest`)."""
        held = np.asarray(points, dtype=np.float64) - self.affine[:-1, -1]
        inverse = self._estimating_inverse
        flat = held.reshape(-1, held.shape[-1])
        reach = 0.0
        if inverse is not None and len(flat) > 1:
            reach = float(np.abs(inverse).sum(axis=1).max()) * max(-flat.min(), flat.max())
        if inverse is None or len(flat) < 2 or not np.isfinite(reach):
            return self.contains_index(self._index_of(held))
        slack = INSIDE_TEST.slack * (1.0 + reach + max(self.size))
        spread: np.ndarray | None = None
        for axis, extent in enumerate(self.size):
            estimate = inverse[axis, 0] * flat[:, 0]
            for column in range(1, flat.shape[1]):
                estimate += inverse[axis, column] * flat[:, column]
            estimate -= (extent - 1) / 2.0
            np.abs(estimate, out=estimate)
            estimate -= extent / 2.0
            spread = estimate if spread is None else np.maximum(spread, estimate, out=spread)
        assert spread is not None
        inside = spread < -slack
        unsure = ~(inside | (spread > slack))
        if unsure.any():
            chosen = flat[unsure]
            chunk = INSIDE_TEST.solved_at_once
            inside[unsure] = np.concatenate(
                [
                    self._solved_inside(chosen[start : start + chunk])
                    for start in range(0, len(chosen), chunk)
                ]
            )
        return inside.reshape(held.shape[:-1])

    def _solved_inside(self, points: np.ndarray) -> np.ndarray:
        """:meth:`contains` of *points* ``(n, D)`` from their solved index. A single point is
        solved with another routine than several are and can come out a unit in the last
        place apart, so it is solved with a copy of itself."""
        held = np.concatenate([points, points]) if len(points) == 1 else points
        return self.contains_index(self._index_of(held))[: len(points)]

    def contains_index(self, index: npt.ArrayLike) -> np.ndarray:
        """``(...)`` bool: :meth:`contains` for an index."""
        held = np.asarray(index, dtype=np.float64)
        inside = None
        for axis, extent in enumerate(self.size):
            along = held[..., axis]
            within = (along >= -0.5) & (along < extent - 0.5)
            inside = within if inside is None else inside & within
        return np.asarray(inside)

    def values(
        self, index: npt.ArrayLike, *, order: Order = 1, fill: float | None = 0.0
    ) -> np.ndarray:
        """The pixels at a continuous index ``(..., d)``, ``(..., *components)``.

        *order* 0 is the nearest pixel (``rint``), gathered as stored: label
        ids keep their integer type and every bit; *order* 1 is linear in every
        axis, float64. *fill* is the value off the grid; None carries the
        nearest edge pixel on past the edge instead.
        """
        held = np.asarray(index, dtype=np.float64)
        if held.shape[-1:] != (self.dimension,):
            raise ValueError(f"an index of this image is (..., {self.dimension})")
        if order == 0:
            return self._nearest_values(held, fill)
        if order != 1:
            raise ValueError("order is 0 (nearest) or 1 (linear)")
        return self._linear_values(held, fill)

    @property
    def _components(self) -> tuple[int, ...]:
        """The shape of one pixel's value (empty for a scalar)."""
        return tuple(int(n) for n in np.shape(self.array)[self.dimension :])

    def _pixels(self, position: np.ndarray) -> np.ndarray:
        """``(n, prod(components))``: the pixels at flat *position* ``(n,)`` of the grid in
        numpy's order, a fresh array. A grid that is not one block of memory (a view, a
        broadcast) is read by index instead of being copied whole."""
        width = math.prod(self._components)
        if self.array.flags.c_contiguous:
            return self.array.reshape(-1, width).take(position, axis=0)
        return self.array[np.unravel_index(position, self.shape)].reshape(-1, width)

    def _nearest_values(self, held: np.ndarray, fill: float | None) -> np.ndarray:
        """:meth:`values` of order 0."""
        position: np.ndarray | int = 0
        outside: np.ndarray | None = None
        stride = 1
        for axis, extent in enumerate(self.size):
            nearest = np.rint(held[..., axis]).astype(np.int64)
            off = (nearest < 0) | (nearest >= extent)
            outside = off if outside is None else outside | off
            position = position + np.clip(nearest, 0, extent - 1) * stride
            stride *= extent
        gathered = self._pixels(np.reshape(position, -1)).reshape(
            held.shape[:-1] + self._components
        )
        if fill is not None:
            gathered[outside] = fill
        return gathered

    def _linear_values(self, held: np.ndarray, fill: float | None) -> np.ndarray:
        """:meth:`values` of order 1: each corner's pixels weighted by the product of the axes'
        weights, added in the corners' order (the pixel at the lower edge for an axis one
        pixel long)."""
        steps: list[np.ndarray] = []
        remaining: list[np.ndarray] = []
        bumps: list[int] = []
        position: np.ndarray | float = 0.0
        stride = 1
        for axis, extent in enumerate(self.size):
            clamped = np.clip(held[..., axis], 0.0, extent - 1.0)
            low = np.clip(np.floor(clamped), 0, max(extent - 2, 0))
            steps.append(clamped - low)
            remaining.append(1.0 - steps[-1])
            position = position + low * stride
            bumps.append(stride if extent >= 2 else 0)
            stride *= extent
        base = np.reshape(position, -1).astype(np.int64)
        weighted = (
            self._weighted_corner(corner, base, bumps, steps, remaining)
            for corner in product((0, 1), repeat=self.dimension)
        )
        first = next(weighted)
        total = np.add(first, 0.0, out=first)
        for term in weighted:
            total += term
        out = np.reshape(total, held.shape[:-1] + self._components)
        if fill is not None:
            out[~self.contains_index(held)] = fill
        return out

    def _weighted_corner(
        self,
        corner: tuple[int, ...],
        base: np.ndarray,
        bumps: list[int],
        steps: list[np.ndarray],
        remaining: list[np.ndarray],
    ) -> np.ndarray:
        """``(n, prod(components))``: the pixels at *corner* (0 the lower pixel of an axis, 1 the
        upper) of each point whose lower corner is flat position *base*, each times its
        weight, the product of the axes' weights in axis order."""
        offset = sum(bump for up, bump in zip(corner, bumps, strict=True) if up)
        factors = [
            step if up else rest for up, step, rest in zip(corner, steps, remaining, strict=True)
        ]
        weight = np.reshape(functools.reduce(operator.mul, factors), -1)
        value = np.asarray(self._pixels(base + offset), dtype=np.float64)
        for column in range(value.shape[1]):
            np.multiply(value[:, column], weight, out=value[:, column])
        return value

    def values_at(
        self, points: npt.ArrayLike, *, order: Order = 1, fill: float | None = 0.0
    ) -> np.ndarray:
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


def _repeated(kind: type[Image], shape: tuple[int, ...], value: np.ndarray, affine: Any) -> Image:
    """An image of *kind* holding *value* at every pixel of *shape*, as a zero-strided array:
    how :meth:`Image.__reduce__` sends a grid."""
    return kind(np.broadcast_to(value, shape), affine)


def _plain(value: Any) -> Any:
    """*value* with every :class:`Image` in it, nested in lists, tuples and dicts, as its array."""
    if isinstance(value, Image):
        return value.array
    if isinstance(value, list | tuple):
        return type(value)(_plain(one) for one in value)
    if isinstance(value, dict):
        return {key: _plain(one) for key, one in value.items()}
    return value
