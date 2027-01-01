"""Registration, ITK's: a method registers a MOVING image to a FIXED one."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, get_args

import cv2
import numpy as np

from langslice.core.geometry.image import Image, Order
from langslice.core.geometry.transforms import AffineTransform, Transform, as_affine

Metric = Literal["mutual_information", "local_correlation", "mean_squares"]
"""A metric by name: mutual information (the default), local correlation or mean squares."""

METRICS: tuple[Metric, ...] = get_args(Metric)

IDENTITY_TOLERANCE = 1e-9
"""How far from the identity an index map may be and still read a grid as it is."""

MASK_THRESHOLD = 0.5
"""A mask pixel of this value or more is compared by a method whose masks are binary (Elastix);
FireANTs weighs each pixel by the mask's value."""


@dataclass(frozen=True)
class FitDefaults:
    """What LangSlice's methods share: *mutual_information_bins* a side, *threads* CPU threads
    one fit takes, and the *random_seed* every sampler and optimizer starts from."""

    mutual_information_bins: int = 32
    threads: int = 8
    random_seed: int = 20261002


FIT = FitDefaults()


@dataclass(frozen=True)
class Landmarks:
    """Corresponding points a fit pulls together: ``fixed_points`` ``(N, 2)`` and
    ``moving_points`` ``(N, D)``, physical points of the fixed and moving images (the atlas's
    are 3-D), one ``weights`` entry each. A method adds their weighted mean distance (weight
    times distance in the fixed image's units, summed and divided by N) to its metric."""

    fixed_points: np.ndarray
    moving_points: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        fixed = np.asarray(self.fixed_points, dtype=np.float64)
        moving = np.asarray(self.moving_points, dtype=np.float64)
        weights = np.asarray(self.weights, dtype=np.float64).reshape(-1)
        if fixed.ndim != 2 or fixed.shape[1] != 2 or moving.ndim != 2:
            raise ValueError("landmark points are (N, 2) fixed points and (N, D) moving points")
        if not len(fixed) or len(moving) != len(fixed) or len(weights) != len(fixed):
            raise ValueError("landmarks are one fixed point, one moving point and one weight each")
        if not (np.isfinite(fixed).all() and np.isfinite(moving).all()):
            raise ValueError("landmark points are finite numbers")
        if not np.isfinite(weights).all() or (weights < 0).any() or not weights.any():
            raise ValueError("landmark weights are finite, not negative, and not all 0")
        object.__setattr__(self, "fixed_points", fixed)
        object.__setattr__(self, "moving_points", moving)
        object.__setattr__(self, "weights", weights)


@dataclass(frozen=True)
class RegistrationResult:
    """A method's answer: ``transform`` (fixed physical points to moving physical points, the
    initial transform included), the method's name, its version, how long it ran and a
    ``warning`` for the registration's note."""

    transform: Transform
    method: str
    version: str = ""
    runtime_s: float = 0.0
    warning: str = ""

    def __repr__(self) -> str:
        kind = type(self.transform).__name__
        return f"RegistrationResult({self.method}, {kind}, {self.runtime_s:.1f} s)"


class RegistrationMethod(Protocol):
    """Anything with ``register``; an integer ``parallel_fits`` on it says how many sections a
    call fits together on threads."""

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Transform | None = None,
        fixed_mask: Image | np.ndarray | None = None,
        moving_mask: Image | np.ndarray | None = None,
        metric: Metric | Sequence[Metric] | None = None,
        weights: Sequence[float] | None = None,
        landmarks: Landmarks | None = None,
    ) -> RegistrationResult:
        """Register *moving* to *fixed*, starting at *initial_transform*, pulling *landmarks*
        together where given (``register`` passes ``landmarks`` only when the caller gave
        some, so a method without them works as before)."""
        ...


@dataclass(frozen=True)
class FixedGrid:
    """One registration on the fixed image's grid: ``fixed`` and ``moving`` ``(H, W, C)``
    float32 (the moving read through the initial transform), ``(H, W)`` float32 mask weights
    in 0..1 or None,
    one weight per channel, the grid's physical ``spacing`` and ``origin``, and the landmarks
    (their moving points brought onto this grid through the initial transform) or None.
    Arrays and numbers only, so it travels to another process; the caller keeps the initial
    transform."""

    fixed: np.ndarray
    moving: np.ndarray
    fixed_mask: np.ndarray | None
    moving_mask: np.ndarray | None
    weights: tuple[float, ...]
    spacing: tuple[float, float]
    origin: tuple[float, float]
    landmarks: Landmarks | None = None

    @property
    def channels(self) -> int:
        """How many channels each image has."""
        return int(self.fixed.shape[-1])

    def field_image(self, displacement: np.ndarray) -> Image:
        """A displacement ``(H, W, 2)`` on this grid as an :class:`Image`."""
        return Image.from_spacing(np.asarray(displacement), self.spacing, self.origin)


def after_initial(initial_transform: Transform | None, step: Transform) -> Transform:
    """A *step* fitted on the fixed grid from the identity, with *initial_transform* after it."""
    initial = AffineTransform.identity(2) if initial_transform is None else initial_transform
    return initial @ step


def channels(image: Image) -> np.ndarray:
    """``(H, W, C)`` float32: a 2-D image's pixels, a channel axis added to a single one."""
    values = np.asarray(image.array, dtype=np.float32)
    if image.dimension != 2 or values.ndim not in (2, 3):
        raise ValueError("a registration image is 2-D, one channel or several (H, W, C)")
    return values[..., None] if values.ndim == 2 else values


def resampled(
    image: Image, transform: Transform, reference: Image, *, order: Order = 1
) -> np.ndarray:
    """*image*'s pixels read at *transform* of every pixel of *reference*, ``(H, W, ...)``,
    0 off it: bilinear (*order* 1) or the nearest pixel, integers kept exactly (0)."""
    values = np.asarray(image.array)
    affine = as_affine(transform)
    height, width = reference.shape
    if affine is not None and image.dimension == 2 and reference.dimension == 2:
        to_index = AffineTransform(image.affine).inverse().matrix @ affine.matrix @ reference.affine
        if image.shape == reference.shape and np.allclose(
            to_index, np.eye(3), atol=IDENTITY_TOLERANCE
        ):
            return values
        flags = (cv2.INTER_NEAREST if order == 0 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        return _per_channel(
            values,
            lambda plane: cv2.warpAffine(plane, to_index[:2], (width, height), flags=flags),
            order,
        )
    points = transform.transform_points(reference.index_to_physical(reference.index_grid()))
    if order == 0:
        return image.values_at(points, order=0, fill=0)
    index = image.physical_to_index(points).astype(np.float32)
    x, y = np.ascontiguousarray(index[..., 0]), np.ascontiguousarray(index[..., 1])
    return _per_channel(values, lambda plane: cv2.remap(plane, x, y, cv2.INTER_LINEAR), order)


def _per_channel(
    values: np.ndarray, warp: Callable[[np.ndarray], np.ndarray], order: Order
) -> np.ndarray:
    """*warp* of each 2-D plane of *values*: nearest in float64, linear in float32."""
    kind = np.float64 if order == 0 else np.float32
    stacked = values[..., None] if values.ndim == 2 else values
    planes = [
        warp(np.ascontiguousarray(stacked[..., k], dtype=kind)) for k in range(stacked.shape[2])
    ]
    out = np.stack(planes, axis=-1).astype(values.dtype if order == 0 else np.float32)
    return out[..., 0] if values.ndim == 2 else out


def _mask(
    mask: Image | np.ndarray | None, own: Image, transform: Transform, reference: Image, name: str
) -> np.ndarray | None:
    """A mask on *reference*'s grid, float32 weights in 0..1: an array on *own*'s grid (bool or
    weights), or an :class:`Image`."""
    if mask is None:
        return None
    if not isinstance(mask, Image) and np.shape(mask) != own.shape:
        raise ValueError(f"{name} is {np.shape(mask)}; its image is {own.shape}")
    held = mask if isinstance(mask, Image) else own.with_array(np.asarray(mask, np.float32))
    values = np.asarray(resampled(held, transform, reference, order=0), np.float32)
    return np.clip(np.nan_to_num(values), 0.0, 1.0)


def on_fixed_grid(
    fixed: Image,
    moving: Image,
    *,
    initial_transform: Transform | None = None,
    fixed_mask: Image | np.ndarray | None = None,
    moving_mask: Image | np.ndarray | None = None,
    weights: Sequence[float] | None = None,
    landmarks: Landmarks | None = None,
) -> FixedGrid:
    """*fixed* (2-D, on an axis-aligned grid) and *moving* (read through *initial_transform*)
    on the fixed image's grid, with as many channels each; a mask is an array on its image's
    grid or an :class:`Image` in its space (None: every pixel); *weights* one per channel;
    *landmarks*' moving points taken back through *initial_transform* onto the fixed grid."""
    linear = fixed.affine[:2, :2]
    if fixed.dimension != 2 or fixed.physical_dimension != 2 or linear[0, 1] or linear[1, 0]:
        raise ValueError("the fixed image is 2-D on an axis-aligned grid")
    initial = AffineTransform.identity(2) if initial_transform is None else initial_transform
    fixed_values, moving_values = channels(fixed), channels(moving)
    count = fixed_values.shape[-1]
    if moving_values.shape[-1] != count:
        raise ValueError(
            f"the fixed image has {count} channels, the moving image {moving_values.shape[-1]}"
        )
    on_fixed = resampled(moving.with_array(moving_values), initial, fixed)
    held = (1.0,) * count if weights is None else tuple(float(w) for w in weights)
    if len(held) != count:
        raise ValueError(f"weights has {len(held)} entries for {count} channels")
    return FixedGrid(
        fixed=np.ascontiguousarray(fixed_values, dtype=np.float32),
        moving=np.ascontiguousarray(np.asarray(on_fixed).reshape(fixed_values.shape), np.float32),
        fixed_mask=_mask(fixed_mask, fixed, AffineTransform.identity(2), fixed, "fixed_mask"),
        moving_mask=_mask(moving_mask, moving, initial, fixed, "moving_mask"),
        weights=held,
        spacing=(float(linear[0, 0]), float(linear[1, 1])),
        origin=(float(fixed.affine[0, 2]), float(fixed.affine[1, 2])),
        landmarks=None if landmarks is None else _on_fixed_grid(landmarks, initial),
    )


def _on_fixed_grid(landmarks: Landmarks, initial: Transform) -> Landmarks:
    """*landmarks* with their moving points where *initial* takes them from on the fixed grid."""
    back = np.asarray(initial.inverse().transform_points(landmarks.moving_points))
    if back.shape != landmarks.fixed_points.shape or not np.isfinite(back).all():
        raise ValueError("a landmark's atlas point does not map back onto the section's plane")
    return Landmarks(landmarks.fixed_points, back, landmarks.weights)


def per_channel(metric: Metric | Sequence[Metric] | None, count: int) -> tuple[Metric, ...]:
    """One metric per channel (mutual information for None); ``ValueError`` for an unknown."""
    if metric is None:
        return ("mutual_information",) * count
    held = (metric,) * count if isinstance(metric, str) else tuple(metric)
    if len(held) != count:
        raise ValueError(f"metric has {len(held)} entries for {count} channels")
    unknown = [str(one) for one in held if one not in METRICS]
    if unknown:
        raise ValueError(f"a metric is one of {', '.join(METRICS)}; got {', '.join(unknown)}")
    return held
