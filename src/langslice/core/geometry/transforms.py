"""Transforms and resampling, ITK's: a transform maps FIXED points to MOVING points.

The section is the fixed image and the atlas the moving one: a transform
takes a point of the section to the atlas point it shows, and
:func:`resample` reads the moving image at the transformed points of the
reference grid. Points are ``(..., n)`` in any number of axes (2-D section
points, 3-D atlas points). ``outer @ inner`` is ``outer`` after ``inner``,
as for matrices; two affines compose into one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from langslice.core.geometry.image import Image, homogeneous

RESAMPLE_BLOCK_ROWS = 256


class Transform(ABC):
    """Fixed points to moving points."""

    @abstractmethod
    def transform_points(self, points: npt.ArrayLike) -> np.ndarray:
        """``(..., m)`` moving points of fixed points ``(..., n)``."""

    @abstractmethod
    def inverse(self) -> Transform:
        """Moving points back to fixed points; ``ValueError`` when there is
        no inverse."""

    def __matmul__(self, inner: Transform) -> Transform:
        return CompositeTransform((inner, self))


@dataclass(frozen=True, eq=False)
class AffineTransform(Transform):
    """``matrix``, ``(m + 1, n + 1)`` on homogeneous points: ``m > n`` embeds
    (a plane's pixels into the 3-D atlas), and its inverse is the
    least-squares projection back."""

    matrix: np.ndarray

    def __post_init__(self) -> None:
        held = np.asarray(self.matrix, dtype=np.float64)
        if held.ndim != 2 or held.shape[0] < 2 or held.shape[1] < 2:
            raise ValueError("an affine is an (m + 1, n + 1) matrix")
        if not np.array_equal(held[-1], np.eye(held.shape[1])[-1]):
            raise ValueError("an affine's last row is [0, ..., 0, 1]")
        object.__setattr__(self, "matrix", held)

    @classmethod
    def identity(cls, dimension: int) -> AffineTransform:
        """The identity on *dimension* axes."""
        return cls(np.eye(dimension + 1))

    def transform_points(self, points: npt.ArrayLike) -> np.ndarray:
        held = _points(points, self.matrix.shape[1] - 1)
        return held @ self.matrix[:-1, :-1].T + self.matrix[:-1, -1]

    def inverse(self) -> AffineTransform:
        linear, shift = self.matrix[:-1, :-1], self.matrix[:-1, -1]
        rows, cols = linear.shape
        if rows < cols:
            raise ValueError("an affine onto fewer axes than it reads has no inverse")
        undone = np.linalg.inv(linear) if rows == cols else np.linalg.pinv(linear)
        return AffineTransform(homogeneous(undone, -undone @ shift))

    def __matmul__(self, inner: Transform) -> Transform:
        if isinstance(inner, AffineTransform):
            return AffineTransform(self.matrix @ inner.matrix)
        return super().__matmul__(inner)


@dataclass(frozen=True, eq=False)
class DisplacementField(Transform):
    """``p + field(p)``: ``field`` is an :class:`Image` whose pixels are
    physical displacements (``(*shape, d)`` on a ``d``-axis grid), read
    linearly, the nearest edge displacement carried on past the edge.
    ``inverse_field`` is the field of the inverse on its own grid (None: no
    inverse is known)."""

    field: Image
    inverse_field: Image | None = None

    def __post_init__(self) -> None:
        for held in (self.field, self.inverse_field):
            if held is None:
                continue
            dims = held.dimension
            if held.physical_dimension != dims or np.shape(held.array) != (*held.shape, dims):
                raise ValueError("a displacement field holds a d-vector on a d-axis grid")

    def transform_points(self, points: npt.ArrayLike) -> np.ndarray:
        held = _points(points, self.field.dimension)
        return held + self.field.values_at(held, order=1, fill=None)

    def inverse(self) -> DisplacementField:
        if self.inverse_field is None:
            raise ValueError("the displacement field has no inverse field")
        return DisplacementField(self.inverse_field, self.field)


@dataclass(frozen=True, eq=False)
class CompositeTransform(Transform):
    """``transforms`` applied first to last (``CompositeTransform((a, b))`` is
    ``b @ a``)."""

    transforms: tuple[Transform, ...]

    def __post_init__(self) -> None:
        flat: list[Transform] = []
        for held in self.transforms:
            flat.extend(held.transforms if isinstance(held, CompositeTransform) else (held,))
        object.__setattr__(self, "transforms", tuple(flat))

    def transform_points(self, points: npt.ArrayLike) -> np.ndarray:
        held = np.asarray(points, dtype=np.float64)
        for step in self.transforms:
            held = step.transform_points(held)
        return held

    def inverse(self) -> CompositeTransform:
        return CompositeTransform(tuple(step.inverse() for step in reversed(self.transforms)))


def resample(
    moving: Image,
    transform: Transform,
    reference: Image,
    *,
    order: int = 1,
    fill: Any = 0.0,
) -> Image:
    """*moving* read at *transform* of every pixel of *reference*, on
    *reference*'s grid (:meth:`Image.values`: *order* 0 gathers labels
    exactly, 1 is linear; *fill* off *moving*'s grid)."""
    blocks = []
    for start in range(0, reference.shape[0], RESAMPLE_BLOCK_ROWS):
        index = reference.index_grid(start, start + RESAMPLE_BLOCK_ROWS)
        points = transform.transform_points(reference.index_to_physical(index))
        blocks.append(moving.values_at(points, order=order, fill=fill))
    return reference.with_array(np.concatenate(blocks, axis=0))


def _points(points: npt.ArrayLike, dimension: int) -> np.ndarray:
    held = np.asarray(points, dtype=np.float64)
    if held.shape[-1:] != (dimension,):
        raise ValueError(f"the transform reads points (..., {dimension}); got {held.shape}")
    return held
