"""Registration, ITK's: a method registers a MOVING image to a FIXED one."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    Transform,
)

Metric = str | Callable[..., Any]
"""A metric by name (``mutual_information``, ``local_correlation``,
``mean_squares``, or an engine's own name) or a callable the engine calls."""

IDENTITY_TOLERANCE = 1e-9
"""How far from the identity an index map may be and still read a grid as it is."""

MASK_THRESHOLD = 0.5
"""A mask pixel of this value or more is compared (a weight, or True)."""


@dataclass(frozen=True)
class RegistrationResult:
    """A method's answer: ``transform`` (fixed physical points to moving
    physical points, the initial transform included), the method's name, its
    engine's version, how long it ran and the ``parameters`` it ran with."""

    transform: Transform
    method: str
    version: str = ""
    runtime_s: float = 0.0
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        """The method, the transform's type and the runtime; ``parameters`` holds the rest
        (an Elastix parameter map runs to kilobytes)."""
        return (
            f"RegistrationResult({self.method}, {type(self.transform).__name__}, "
            f"{self.runtime_s:.1f} s)"
        )


@dataclass(frozen=True)
class RegistrationInputs:
    """What a registration starts from, as a preprocessing step takes and
    returns it: the ``fixed`` and ``moving`` images, the
    ``initial_transform`` (None: the identity), the masks (None: every
    pixel), ``labels``, the atlas's region ids on the moving image's grid
    (None when no step needs them), and per channel of the images:
    ``weights`` (None: each 1), ``metric`` (None, or one per channel, None
    where the method's own) and ``keep_values`` (True where a preparation
    keeps the channel's own values rather than stretching them). ``report`` is what steps say of
    what they did (``warnings``: plain sentences) and :func:`~langslice.engines.register` keeps.
    ``moving_initial_transform`` is ITK's: a transform of moving points the moving image was
    already read through (a step that resampled it through a warp sets it), applied after the
    method's transform and not fitted; :func:`~langslice.engines.register` composes the method's
    result with it (None: nothing to compose)."""

    fixed: Image
    moving: Image
    initial_transform: Transform | None = None
    moving_initial_transform: Transform | None = None
    fixed_mask: Image | np.ndarray | None = None
    moving_mask: Image | np.ndarray | None = None
    labels: Image | None = None
    weights: tuple[float, ...] | None = None
    metric: tuple[Metric | None, ...] | None = None
    keep_values: tuple[bool, ...] = ()
    report: dict[str, Any] = field(default_factory=dict)


Preprocess = Callable[[RegistrationInputs], RegistrationInputs]
"""A preprocessing step: :class:`RegistrationInputs` in, the same kind out."""


class RegistrationMethod(Protocol):
    """Anything with ``register``: LangSlice's Elastix and FireANTs methods,
    or an object of the caller's own."""

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Transform | None = None,
        fixed_mask: Image | np.ndarray | None = None,
        moving_mask: Image | np.ndarray | None = None,
        metric: Metric | Sequence[Metric | None] | None = None,
        regularizer: Any = None,
        weights: Sequence[float] | None = None,
    ) -> RegistrationResult:
        """Register *moving* to *fixed*, starting at *initial_transform*."""
        ...


@dataclass(frozen=True)
class FixedGrid:
    """One registration on the fixed image's grid (rows by columns).

    ``fixed`` and ``moving`` are ``(H, W, C)`` float32, the moving image read
    through ``initial`` at every fixed pixel; ``fixed_mask`` and
    ``moving_mask`` are ``(H, W)`` bool or None (every pixel compared);
    ``weights`` has one weight per channel; ``spacing`` and ``origin`` are the
    grid's physical ``(x, y)`` step and the point of pixel ``(0, 0)``. It holds
    arrays and numbers only, so it travels to a worker process or the engine
    service; the caller keeps the initial transform (:func:`after_initial`).
    """

    fixed: np.ndarray
    moving: np.ndarray
    fixed_mask: np.ndarray | None
    moving_mask: np.ndarray | None
    weights: tuple[float, ...]
    spacing: tuple[float, float]
    origin: tuple[float, float]

    @property
    def channels(self) -> int:
        """How many channels each image has."""
        return int(self.fixed.shape[-1])

    def field_image(self, displacement: np.ndarray) -> Image:
        """A displacement ``(H, W, 2)`` on this grid as an :class:`Image`."""
        return Image.from_spacing(np.asarray(displacement), self.spacing, self.origin)


def moving_scale(initial: Transform, fixed: Image) -> float:
    """Moving units per fixed unit at the fixed image's centre: the square root of the area a
    fixed pixel takes there through *initial*, over its own."""
    centre = fixed.index_to_physical((np.asarray(fixed.shape[::-1], np.float64) - 1.0) / 2.0)
    step = np.diag(fixed.affine[:2, :2])
    points = np.stack([centre, centre + [step[0], 0.0], centre + [0.0, step[1]]])
    moved = initial.transform_points(points)
    across, down = moved[1] - moved[0], moved[2] - moved[0]
    area = math.sqrt(max(float(across @ across * (down @ down) - (across @ down) ** 2), 0.0))
    return math.sqrt(area / abs(float(step[0] * step[1])))


def after_initial(initial_transform: Transform | None, step: Transform) -> Transform:
    """The whole transform of a *step* fitted on the fixed grid from the
    identity (:func:`on_fixed_grid`): *initial_transform* (None: the
    identity) after it."""
    initial = AffineTransform.identity(2) if initial_transform is None else initial_transform
    return initial @ step


def channels(image: Image) -> np.ndarray:
    """``(H, W, C)`` float32: a 2-D image's pixels, a channel axis added to a
    single-channel one."""
    values = np.asarray(image.array, dtype=np.float32)
    if image.dimension != 2 or values.ndim not in (2, 3):
        raise ValueError("a registration image is 2-D, one channel or several (H, W, C)")
    return values[..., None] if values.ndim == 2 else values


def resampled(
    image: Image, transform: Transform, reference: Image, *, order: int = 1
) -> np.ndarray:
    """*image*'s pixels read at *transform* of every pixel of *reference*,
    ``(H, W, *components)``; 0 off *image*. Bilinear with *order* 1, the
    nearest pixel (integers kept exactly) with 0. An affine between 2-D grids
    runs as OpenCV's ``warpAffine``; a grid already on *reference* is read
    as it is."""
    values = np.asarray(image.array)
    to_index = index_map(image, transform, reference)
    height, width = reference.shape
    if to_index is not None:
        if image.shape == reference.shape and np.allclose(
            to_index, np.eye(3), atol=IDENTITY_TOLERANCE
        ):
            return values
        return _per_channel(
            values,
            lambda plane: cv2.warpAffine(
                plane,
                to_index[:2],
                (width, height),
                flags=(cv2.INTER_NEAREST if order == 0 else cv2.INTER_LINEAR)
                | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ),
            order,
        )
    points = transform.transform_points(reference.index_to_physical(reference.index_grid()))
    if order == 0:
        return image.values_at(points, order=0, fill=0)
    index = image.physical_to_index(points).astype(np.float32)
    return _per_channel(
        values,
        lambda plane: cv2.remap(
            plane,
            np.ascontiguousarray(index[..., 0]),
            np.ascontiguousarray(index[..., 1]),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ),
        order,
    )


def index_map(image: Image, transform: Transform, reference: Image) -> np.ndarray | None:
    """3x3: *reference*'s 2-D index to *image*'s 2-D index through
    *transform* when it is affine; None otherwise."""
    affine = collapsed(transform)
    if affine is None or image.dimension != 2 or reference.dimension != 2:
        return None
    to_index = AffineTransform(image.affine).inverse().matrix
    return to_index @ affine.matrix @ reference.affine


def collapsed(transform: Transform) -> AffineTransform | None:
    """*transform* as one affine when every step of it is one; else None."""
    if isinstance(transform, AffineTransform):
        return transform
    if isinstance(transform, CompositeTransform) and all(
        isinstance(step, AffineTransform) for step in transform.transforms
    ):
        product = AffineTransform.identity(_input_axes(transform.transforms[0]))
        for step in transform.transforms:
            product = step @ product
        assert isinstance(product, AffineTransform)
        return product
    return None


def _input_axes(transform: Transform) -> int:
    """The axes of the points an affine *transform* reads."""
    assert isinstance(transform, AffineTransform)
    return transform.matrix.shape[1] - 1


def _per_channel(
    values: np.ndarray, warp: Callable[[np.ndarray], np.ndarray], order: int
) -> np.ndarray:
    """*warp* of each 2-D plane of *values*: nearest in float64, linear in float32."""
    kind = np.float64 if order == 0 else np.float32
    if values.ndim == 2:
        return warp(values.astype(kind)).astype(values.dtype if order == 0 else np.float32)
    planes = [
        warp(np.ascontiguousarray(values[..., k], dtype=kind)) for k in range(values.shape[2])
    ]
    return np.stack(planes, axis=-1).astype(values.dtype if order == 0 else np.float32)


def _mask(
    mask: Image | np.ndarray | None,
    own: Image,
    transform: Transform,
    reference: Image,
    name: str,
) -> np.ndarray | None:
    """A mask on *reference*'s grid: an array on *own*'s grid, or an :class:`Image` there."""
    if mask is None:
        return None
    held = mask if isinstance(mask, Image) else own.with_array(np.asarray(mask))
    if held.shape != own.shape and not isinstance(mask, Image):
        raise ValueError(f"{name} is {np.shape(mask)}; its image is {own.shape}")
    return np.asarray(resampled(held, transform, reference, order=0)) >= MASK_THRESHOLD


def on_fixed_grid(
    fixed: Image,
    moving: Image,
    *,
    initial_transform: Transform | None = None,
    fixed_mask: Image | np.ndarray | None = None,
    moving_mask: Image | np.ndarray | None = None,
    weights: Sequence[float] | None = None,
) -> FixedGrid:
    """*fixed* and *moving* on the fixed image's grid (:class:`FixedGrid`).

    *fixed* is a 2-D image on an axis-aligned grid; *moving* any 2-D image in
    the space *initial_transform* (default the identity) maps fixed points
    into, with as many channels as *fixed*. *fixed_mask* is an array on the
    fixed grid or an :class:`Image` in fixed space; *moving_mask* an array on
    the moving grid or an :class:`Image` in moving space; True where the images
    are compared, None for every pixel. *weights* weigh the channels (each 1 by
    default).
    """
    linear = fixed.affine[:2, :2]
    if fixed.dimension != 2 or fixed.physical_dimension != 2 or linear[0, 1] or linear[1, 0]:
        raise ValueError("the fixed image is 2-D on an axis-aligned grid")
    initial = AffineTransform.identity(2) if initial_transform is None else initial_transform
    fixed_values = channels(fixed)
    moving_values = channels(moving)
    if moving_values.shape[-1] != fixed_values.shape[-1]:
        raise ValueError(
            f"the fixed image has {fixed_values.shape[-1]} channels, "
            f"the moving image {moving_values.shape[-1]}"
        )
    on_fixed = resampled(moving.with_array(moving_values), initial, fixed)
    count = fixed_values.shape[-1]
    held = (1.0,) * count if weights is None else tuple(float(w) for w in weights)
    if len(held) != count:
        raise ValueError(f"weights has {len(held)} entries for {count} channels")
    identity = AffineTransform.identity(2)
    return FixedGrid(
        fixed=np.ascontiguousarray(fixed_values, dtype=np.float32),
        moving=np.ascontiguousarray(np.asarray(on_fixed).reshape(fixed_values.shape), np.float32),
        fixed_mask=_mask(fixed_mask, fixed, identity, fixed, "fixed_mask"),
        moving_mask=_mask(moving_mask, moving, initial, fixed, "moving_mask"),
        weights=held,
        spacing=(float(linear[0, 0]), float(linear[1, 1])),
        origin=(float(fixed.affine[0, 2]), float(fixed.affine[1, 2])),
    )


def per_channel(
    metric: Metric | Sequence[Metric | None] | None, count: int, default: Metric
) -> tuple[Metric, ...]:
    """One metric per channel: *metric* for every channel, a sequence of one
    per channel (None entries *default*), or *default* for None."""
    if metric is None:
        return (default,) * count
    if isinstance(metric, str) or callable(metric):
        return (metric,) * count
    held = tuple(default if one is None else one for one in metric)
    if len(held) != count:
        raise ValueError(f"metric has {len(held)} entries for {count} channels")
    return held
