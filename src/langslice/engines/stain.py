"""Preprocessing steps a caller names (resampling to a pixel size, an edge channel), and the
engines' shared numbers.

Each step is a callable of a :class:`~langslice.core.geometry.registration.RegistrationInputs`
that returns one (``register``'s *preprocess*), usable alone and in any order; none runs unless
a caller names it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import (
    MASK_THRESHOLD,
    RegistrationInputs,
    channels,
    collapsed,
    index_map,
)
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.core.sections.mask_shapes import grown

MUTUAL_INFORMATION_BINS = 32


FIT_THREADS = 8


RANDOM_SEED = 20261002


def edge_image(image: np.ndarray, region: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gradient magnitude after a light Gaussian, scaled to [0, 1] inside *region*."""
    smooth = cv2.GaussianBlur(np.asarray(image, dtype=np.float32), (0, 0), max(sigma_px, 0.5))
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    values = magnitude[region] if region.any() else magnitude.ravel()
    top = float(np.percentile(values, 99.0)) if values.size else 0.0
    if top <= 0:
        return np.zeros(magnitude.shape, dtype=np.float32)
    return np.clip(magnitude / top, 0.0, 1.0).astype(np.float32)


def _fill_from_surroundings(image: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """*image* with *hole* filled by OpenCV's Telea inpainting (no step at its rim)."""
    top = float(image.max()) or 1.0
    scaled = np.clip(image / top * 255.0, 0, 255).astype(np.uint8)
    filled = cv2.inpaint(scaled, hole.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return np.where(hole, filled.astype(np.float32) / 255.0 * top, image).astype(np.float32)


def _on_grid(mask: Image | np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    held = np.asarray(mask.array if isinstance(mask, Image) else mask)
    if held.shape[:2] != shape[:2]:
        raise ValueError(f"{name} is {held.shape}; its image is {shape[:2]}")
    return held


def _compared(mask: Image | np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Bool: where *mask* (on an image of *shape*) is compared."""
    return np.asarray(_on_grid(mask, shape, name), dtype=np.float32) >= MASK_THRESHOLD


def _one_grid(inputs: RegistrationInputs, step: str) -> tuple[np.ndarray, np.ndarray]:
    """Both images' channels, which *step* reads on one pixel grid."""
    fixed, moving = channels(inputs.fixed), channels(inputs.moving)
    if fixed.shape[:2] != moving.shape[:2]:
        raise ValueError(
            f"{step} reads both images on one pixel grid; the fixed image is "
            f"{fixed.shape[:2]}, the moving {moving.shape[:2]} (ResampleToSpacing them first)"
        )
    return fixed, moving


@dataclass(frozen=True)
class ResampleToSpacing:
    """Both images on one working grid of about *spacing_um* over the fixed image (never finer than
    it): the fixed image area-averaged onto it, the moving image read there through the initial
    transform (bilinear), the labels and the moving mask by the nearest pixel, the fixed mask's
    weights area-averaged. The moving image's grid is the working grid placed in the moving space
    by the initial transform, so it still maps fixed points to moving points. An initial transform
    that is not an affine (``initial_transform="current"``, a held warp) is read exactly, and the
    working grid is placed by its least-squares affine: that affine becomes the initial transform
    and the rest of it the ``moving_initial_transform``, which ``register`` composes with the
    method's result. The fixed image is 2-D on a square-pixel grid; the working grid is at least
    *least_px* pixels a side.
    """

    spacing_um: float = 20.0
    least_px: int = 8

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* on the working grid (``ValueError`` for inputs it cannot place)."""
        fixed, moving = inputs.fixed, inputs.moving
        spacing = fixed.spacing
        if fixed.dimension != 2 or abs(spacing[0] - spacing[1]) > (1e-9 * spacing[0]):
            raise ValueError("ResampleToSpacing takes a 2-D fixed image on a square-pixel grid")
        fixed_values, moving_values = channels(fixed), channels(moving)
        size = fixed.size
        step = float(spacing[0])
        factor = min(1.0, step / (self.spacing_um / 1000.0))
        grid_size = (
            max(self.least_px, int(round(size[0] * factor))),
            max(self.least_px, int(round(size[1] * factor))),
        )
        sx, sy = step * size[0] / grid_size[0], step * size[1] / grid_size[1]
        origin = np.array([0.5 * sx - 0.5 * step, 0.5 * sy - 0.5 * step]) + fixed.origin
        working = Image.grid(
            (grid_size[1], grid_size[0]),
            np.array([[sx, 0.0, origin[0]], [0.0, sy, origin[1]], [0.0, 0.0, 1.0]]),
        )
        initial = inputs.initial_transform or AffineTransform.identity(2)
        linear = collapsed(initial)
        warped = linear is None
        if linear is None:
            linear = least_squares_affine(initial, working)
        to_native = index_map(moving, linear, working)
        if to_native is None:
            raise ValueError("ResampleToSpacing reads a 2-D moving image")
        height, width = grid_size[1], grid_size[0]
        if warped:
            points = initial.transform_points(working.index_to_physical(working.index_grid()))
            coords = moving.physical_to_index(points)
        else:
            yy, xx = np.indices((height, width), dtype=np.float64)
            coords = np.stack(
                [to_native[k, 0] * xx + to_native[k, 1] * yy + to_native[k, 2] for k in range(2)],
                -1,
            )
        on_moving = moving.affine @ to_native
        fixed_layers = [
            _area_down(np.ascontiguousarray(fixed_values[..., k]), grid_size)
            for k in range(fixed_values.shape[-1])
        ]
        moving_layers = [
            _read_linear(np.ascontiguousarray(moving_values[..., k]), to_native, coords, warped)
            for k in range(moving_values.shape[-1])
        ]
        labels = None
        if inputs.labels is not None:
            native_labels = _on_grid(inputs.labels, moving.shape, "labels")
            labels = Image(_gathered(native_labels, coords), on_moving)
        fixed_mask = None
        if inputs.fixed_mask is not None:
            weights = _on_grid(inputs.fixed_mask, fixed.shape, "fixed_mask").astype(np.float32)
            fixed_mask = _area_down(weights, grid_size)
        moving_mask = None
        if inputs.moving_mask is not None:
            left_out = ~_compared(inputs.moving_mask, moving.shape, "moving_mask")
            moving_mask = ~_gathered(left_out, coords)
        return replace(
            inputs,
            fixed=working.with_array(_stacked(fixed_layers)),
            moving=Image(_stacked(moving_layers), on_moving),
            initial_transform=linear if warped else inputs.initial_transform,
            moving_initial_transform=_then(
                inputs.moving_initial_transform, initial, linear, warped
            ),
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            labels=labels,
        )


def _then(
    held: Transform | None, initial: Transform, linear: AffineTransform, warped: bool
) -> Transform | None:
    """The moving initial transform after a resampling: *held* (an earlier one), then, when the
    initial transform was a warp, the part of it its least-squares affine *linear* leaves."""
    if not warped:
        return held
    rest = initial @ linear.inverse()
    return rest if held is None else held @ rest


def least_squares_affine(transform: Transform, grid: Image) -> AffineTransform:
    """The affine nearest *transform* over the pixel centres of *grid*, by least squares."""
    points = grid.index_to_physical(grid.index_grid()).reshape(-1, 2)
    moved = transform.transform_points(points)
    moved = moved.reshape(-1, moved.shape[-1])
    known = np.isfinite(moved).all(axis=1)
    if int(known.sum()) < 3:
        raise ValueError("the initial transform maps too few working grid points to read")
    basis = np.concatenate([points[known], np.ones((int(known.sum()), 1))], axis=1)
    solved, *_ = np.linalg.lstsq(basis, moved[known], rcond=None)
    return AffineTransform(homogeneous(solved[:2].T, solved[2]))


def _read_linear(
    values: np.ndarray, to_native: np.ndarray, coords: np.ndarray, warped: bool
) -> np.ndarray:
    """*values* read bilinearly at the working grid: through the affine *to_native*, or at the
    native pixels *coords* where the initial transform is a warp; 0 off the grid."""
    plane = values.astype(np.float32)
    height, width = coords.shape[:2]
    if warped:
        return cv2.remap(
            plane,
            np.ascontiguousarray(coords[..., 0], dtype=np.float32),
            np.ascontiguousarray(coords[..., 1], dtype=np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return cv2.warpAffine(
        plane,
        np.linalg.inv(to_native)[:2],
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


@dataclass(frozen=True)
class EdgeChannel:
    """A second channel on each side after the first: the gradient magnitude of the first after a
    Gaussian of *sigma_um* (scaled inside each side's mask), both images on one pixel grid. On the
    moving side, the pixels the moving mask leaves out inside the atlas brain are first filled from
    their surroundings, so a masked-out patch draws no edge. The channel is compared at *weight*
    by the first channel's metric; a caller's ``weights`` name the channels before it is added.
    """

    sigma_um: float = 30.0
    weight: float = 1.0

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* with the edge channel."""
        fixed_values, moving_values = _one_grid(inputs, "EdgeChannel")
        shape = fixed_values.shape
        count = shape[-1]
        everywhere = np.ones(shape[:2], dtype=bool)
        fixed_region = (
            everywhere
            if inputs.fixed_mask is None
            else _compared(inputs.fixed_mask, shape, "fixed_mask")
        )
        moving_region = (
            everywhere
            if inputs.moving_mask is None
            else _compared(inputs.moving_mask, shape, "moving_mask")
        )
        sigma_px = self.sigma_um / 1000.0 / float(np.mean(inputs.fixed.spacing))
        source = np.ascontiguousarray(moving_values[..., 0])
        hole = ~moving_region
        if inputs.labels is not None:
            hole &= _on_grid(inputs.labels, shape, "labels") != 0
        if hole.any():
            source = _fill_from_surroundings(source, grown(hole, 1.0) > 0)
        fixed_layers = [fixed_values[..., k] for k in range(count)]
        moving_layers = [moving_values[..., k] for k in range(count)]
        first = np.ascontiguousarray(fixed_values[..., 0])
        fixed_layers.insert(1, edge_image(first, fixed_region, sigma_px))
        moving_layers.insert(1, edge_image(source, moving_region, sigma_px))
        weights = list(inputs.weights or (1.0,) * count)
        metric = list(inputs.metric or (None,) * count)
        weights.insert(1, float(self.weight))
        metric.insert(1, metric[0])
        return replace(
            inputs,
            fixed=inputs.fixed.with_array(_stacked(fixed_layers)),
            moving=inputs.moving.with_array(_stacked(moving_layers)),
            weights=tuple(weights),
            metric=tuple(metric),
        )


def _area_down(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """*image* area-averaged down to *size* ``(width, height)`` (as it is at that size)."""
    if tuple(image.shape[1::-1]) == size:
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _gathered(values: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """*values* gathered at ``(H, W, 2)`` ``[x, y]`` pixels by the nearest pixel, as stored
    (ids keep every bit); 0 off the grid."""
    x, y = coordinates[..., 0], coordinates[..., 1]
    height, width = values.shape
    ix, iy = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    result = np.zeros(x.shape, dtype=values.dtype)
    result[inside] = values[iy[inside], ix[inside]]
    return result


def _stacked(layers: list[np.ndarray]) -> np.ndarray:
    """One layer as it is, several as channels, float32."""
    if len(layers) == 1:
        return np.ascontiguousarray(layers[0], dtype=np.float32)
    return np.ascontiguousarray(np.stack(layers, axis=-1), dtype=np.float32)
