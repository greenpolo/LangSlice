"""The pair SPOmiAlign sees: a section and its atlas plane on one canvas."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.refusal import RefusedError
from langslice.engines.spomialign_fit import engine
from langslice.engines.spomialign_fit.matching import H as WORK_H
from langslice.engines.spomialign_fit.matching import W as WORK_W
from langslice.job.given_images import fixed_on_grid, moving_on_plane
from langslice.job.masks import damage_margin_um, damage_mask
from langslice.job.section import Section

CANVAS_EDGE = 1536
POINT_ROW = 1024

SectionImage = str | Image | np.ndarray
"""A section image by name, or one of your own as ``register`` takes it: a fixed image grid array
or an ``Image`` in the section's millimetres, one grey channel, 0..255."""

AtlasImage = str | Image | np.ndarray
"""An atlas image by name, a volume on the atlas grid, or an ``Image`` in atlas micrometres."""


@dataclass(frozen=True)
class CanvasSettings:
    """How a pair is drawn: the warp's Gaussian *smoothness_um*, the *atlas_window* percentiles
    of the atlas image inside the brain that map to black and to white, and the
    *max_match_shift_um* a match's two ends may lie apart (None: no limit)."""

    smoothness_um: float
    atlas_window: tuple[float, float]
    max_match_shift_um: float | None


def point_rows(values: np.ndarray) -> np.ndarray:
    """A 1-D array of point coordinates laid out as rows of :data:`POINT_ROW` (the
    last padded with its last value), for a 2-D sampler; ``[:n]`` of the
    result's ravel gives the points back.
    """
    flat = np.ravel(np.asarray(values, dtype=np.float64))
    pad = (-len(flat)) % POINT_ROW if len(flat) > POINT_ROW else 0
    if pad:
        flat = np.concatenate([flat, np.full(pad, flat[-1])])
    return flat.reshape(-1, min(len(flat), POINT_ROW) or 1)


def sample_pixels(array: np.ndarray, points: np.ndarray) -> np.ndarray:
    """*array* read bilinearly at ``(..., 2)`` ``(x, y)`` pixel *points*, edges replicated; a
    trailing channel axis for a 3-D *array*."""
    shape = points.shape[:-1]
    flat = np.asarray(points, np.float32).reshape(-1, 2)
    xs, ys = point_rows(flat[:, 0]).astype(np.float32), point_rows(flat[:, 1]).astype(np.float32)
    planes = [array] if array.ndim == 2 else [array[..., c] for c in range(array.shape[2])]
    read = [
        cv2.remap(
            np.ascontiguousarray(plane, dtype=np.float32),
            xs,
            ys,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(-1)[: len(flat)]
        for plane in planes
    ]
    if array.ndim == 3:
        return np.stack(read, -1).reshape(*shape, len(read))
    return read[0].reshape(shape)


def section_rgb(section: Section, image: SectionImage) -> np.ndarray:
    """The section image *image* on the fixed image grid as RGB ``uint8`` (three equal planes);
    refused for one of more than one channel."""
    if isinstance(image, str):
        grey = np.asarray(section.image(image).array).astype(np.uint8)
    else:
        values = np.asarray(fixed_on_grid(image, section).array, dtype=np.float64)
        if values.ndim != 2:
            raise RefusedError(
                f"{section.id}: the section image is one grey channel on the fixed image grid; "
                f"got {values.shape}",
            )
        grey = np.clip(values, 0.0, 255.0).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


def atlas_plane_image(section: Section, image: AtlasImage) -> np.ndarray:
    """The atlas image *image* on the section's native plane pixels, float32."""
    return np.asarray(moving_on_plane(image, section, section.slice_plane).array, np.float32)


def _moving_to_fixed(section: Section) -> np.ndarray:
    """3x3: native atlas pixels to fixed image grid pixels under the section's linear placement."""
    return np.linalg.inv(np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]]))


def _slide_colour(stain: np.ndarray) -> tuple[float, ...]:
    """The slide's colour: the median of the image's border per channel."""
    border = np.concatenate([stain[0], stain[-1], stain[:, 0], stain[:, -1]])
    return tuple(float(v) for v in np.median(border, axis=0))


def _canvas_scale(shape: tuple[int, int]) -> int:
    """How many times finer than the grid the canvas is."""
    return max(1, round(CANVAS_EDGE / max(shape)))


def _atlas_picture(
    image: np.ndarray, labels: np.ndarray, window: tuple[float, float]
) -> np.ndarray:
    """The atlas image as SPOmiAlign's reference looks, a brightfield Nissl plate (white background,
    dense tissue dark; the *window* percentiles inside the brain map to black ink and to white),
    uint8 RGB.
    """
    inside = labels > 0
    values = image[inside] if inside.any() else image.ravel()
    lo, hi = np.percentile(values.astype(np.float32), list(window))
    scaled = np.clip((image.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    grey = (255 * (1.0 - scaled)).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


@dataclass(frozen=True)
class Pair:
    """The pair SPOmiAlign sees on one canvas and how the canvas maps back.

    ``target`` is the atlas image and ``source`` the section, both ``(h, w, 3)`` uint8; ``keep`` is
    False in the damage zone and ``section_keep`` where the section mask is below one half (None
    without a mask); ``to_canvas`` maps fixed image grid px to canvas px (3 x 3) and ``from_canvas``
    canvas px to the grid of the lookup (native atlas px, or with a deformation the fixed image
    grid, read through ``applied``, the deformation as native atlas px at every fixed image grid
    pixel); ``smoothing_px`` is the field's Gaussian sigma and ``max_shift_px`` the furthest a
    match's two ends may lie apart on the canvas (None: no limit).
    """

    target: np.ndarray
    source: np.ndarray
    keep: np.ndarray
    section_keep: np.ndarray | None
    to_canvas: np.ndarray
    from_canvas: np.ndarray
    applied: np.ndarray | None
    smoothing_px: float
    max_shift_px: float | None = None

    @property
    def on_grid(self) -> bool:
        """Whether the canvas is the fixed image grid, through the section's deformation."""
        return self.applied is not None

    def engine_pair(self) -> engine.EnginePair:
        """The pair as the engine takes it."""
        return engine.EnginePair(
            target=self.target,
            source=self.source,
            keep=self.keep,
            smoothing_px=self.smoothing_px,
            section_keep=self.section_keep,
            max_shift_px=self.max_shift_px,
        )


@dataclass(frozen=True)
class _Canvas:
    """One section's canvas before the pair is made."""

    plate: np.ndarray
    damage: np.ndarray
    source: np.ndarray
    section_keep: np.ndarray | None
    scale: np.ndarray
    to_canvas: np.ndarray
    um_per_px: float


def _grid_canvas(
    section: Section,
    stain: np.ndarray,
    applied: np.ndarray,
    picture: np.ndarray,
    zone: np.ndarray,
    weights: np.ndarray | None,
) -> _Canvas:
    """The canvas on the fixed image grid, through the section's deformation (atlas plate and damage
    zone resampled through it, the section resized to it).
    """
    gh, gw = applied.shape[:2]
    k = _canvas_scale((gh, gw))
    size = (gw * k, gh * k)
    plate = cv2.remap(
        picture,
        applied[..., 0],
        applied[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    damage = cv2.remap(
        zone.astype(np.uint8),
        applied[..., 0],
        applied[..., 1],
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    section_keep = (
        None
        if weights is None
        else cv2.resize(weights, size, interpolation=cv2.INTER_LINEAR) >= 0.5
    )
    plane_px = float(np.mean(section.plane.px_um))
    placed = _moving_to_fixed(section)
    scale = engine.resize_map((gw, gh), size)
    return _Canvas(
        plate=plate,
        damage=damage,
        source=cv2.resize(stain, size, interpolation=cv2.INTER_LINEAR),
        section_keep=section_keep,
        scale=scale,
        to_canvas=scale,
        um_per_px=plane_px / float(np.sqrt(abs(np.linalg.det(placed[:2, :2])))) / k,
    )


def _plane_canvas(
    section: Section,
    stain: np.ndarray,
    picture: np.ndarray,
    zone: np.ndarray,
    weights: np.ndarray | None,
) -> _Canvas:
    """The canvas on the atlas plane's grid, the section resampled through its linear placement."""
    h, w = zone.shape
    k = _canvas_scale((h, w))
    size = (w * k, h * k)
    scale = engine.resize_map((w, h), size)
    start = _moving_to_fixed(section)
    to_grid = (start @ np.linalg.inv(scale))[:2]
    source = cv2.warpAffine(
        stain,
        to_grid,
        size,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_slide_colour(stain),
    )
    section_keep = (
        None
        if weights is None
        else cv2.warpAffine(
            weights,
            to_grid,
            size,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        >= 0.5
    )
    return _Canvas(
        plate=picture,
        damage=zone.astype(np.uint8),
        source=source,
        section_keep=section_keep,
        scale=scale,
        to_canvas=scale @ np.linalg.inv(start),
        um_per_px=float(np.mean(section.plane.px_um)) / k,
    )


def pair_inputs(
    section: Section,
    stain: np.ndarray,
    plane_image: np.ndarray,
    labels: np.ndarray,
    *,
    weights: np.ndarray | None,
    applied: np.ndarray | None,
    settings: CanvasSettings,
) -> Pair:
    """The pair SPOmiAlign sees, on one canvas: the section image *stain* (RGB on the fixed image
    grid) and the atlas image *plane_image* (*labels* its annotation, both on the section's native
    plane), over the atlas plane through the linear placement, or with *applied* (the section's
    deformation as native pixels of every fixed image grid pixel) over the fixed image grid through
    it. *weights* (a section mask on the fixed image grid) becomes ``section_keep``, True where the
    weight is at least one half.
    """
    picture = _atlas_picture(plane_image, labels, settings.atlas_window)
    if section.damaged_regions:
        picture[damage_mask(section)] = 255
        zone = damage_mask(section, margin_um=damage_margin_um(section))
    else:
        zone = np.zeros(labels.shape, bool)
    if applied is not None:
        canvas = _grid_canvas(section, stain, applied, picture, zone, weights)
    else:
        canvas = _plane_canvas(section, stain, picture, zone, weights)
    size = (canvas.source.shape[1], canvas.source.shape[0])
    keep = ~cv2.resize(canvas.damage, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    work_um = canvas.um_per_px * float(np.mean([size[0] / WORK_W, size[1] / WORK_H]))
    shift_um = settings.max_match_shift_um
    return Pair(
        target=cv2.resize(canvas.plate, size, interpolation=cv2.INTER_LINEAR),
        source=canvas.source,
        keep=keep,
        section_keep=canvas.section_keep,
        to_canvas=canvas.to_canvas,
        from_canvas=np.linalg.inv(canvas.scale),
        applied=applied,
        smoothing_px=settings.smoothness_um / work_um,
        max_shift_px=None if shift_um is None else shift_um / canvas.um_per_px,
    )
