"""The pair SPOmiAlign sees: a section and its atlas plane on one canvas."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from langslice.engines import blocks
from langslice.engines.pixels import slide_colour
from langslice.engines.spomialign_fit import engine
from langslice.engines.spomialign_fit.matching import H as WORK_H
from langslice.engines.spomialign_fit.matching import W as WORK_W
from langslice.job.masks import damage_marked, damage_zone
from langslice.job.section import Section

CANVAS_EDGE = 1536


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
        """Say whether the canvas is the fixed image grid, through the section's deformation."""
        return self.applied is not None

    def engine_pair(self) -> engine.EnginePair:
        """Return the pair as the engine takes it."""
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
    """Hold one section's canvas before the pair is made."""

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
    placed = blocks.moving_to_fixed(section)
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
    start = blocks.moving_to_fixed(section)
    to_grid = (start @ np.linalg.inv(scale))[:2]
    source = cv2.warpAffine(
        stain,
        to_grid,
        size,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=slide_colour(stain),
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
    smoothness_um: float,
    atlas_window: tuple[float, float],
    max_match_shift_um: float | None = None,
) -> Pair:
    """The pair SPOmiAlign sees, on one canvas: the section image *stain* (RGB on the fixed image
    grid) and the atlas image *plane_image* (*labels* its annotation, both on the section's native
    plane), over the atlas plane through the linear placement, or with *applied* (the section's
    deformation as native pixels of every fixed image grid pixel) over the fixed image grid through
    it. *weights* (a section mask on the fixed image grid) becomes ``section_keep``, True where the
    weight is at least one half. *max_match_shift_um* becomes ``max_shift_px`` in canvas pixels.
    """
    picture = _atlas_picture(plane_image, labels, atlas_window)
    excluded, marked = damage_marked(section), damage_zone(section)
    if excluded is not None:
        picture[excluded] = 255
    zone = marked if marked is not None else np.zeros(labels.shape, bool)
    if applied is not None:
        canvas = _grid_canvas(section, stain, applied, picture, zone, weights)
    else:
        canvas = _plane_canvas(section, stain, picture, zone, weights)
    size = (canvas.source.shape[1], canvas.source.shape[0])
    keep = ~cv2.resize(canvas.damage, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    work_um = canvas.um_per_px * float(np.mean([size[0] / WORK_W, size[1] / WORK_H]))
    return Pair(
        target=cv2.resize(canvas.plate, size, interpolation=cv2.INTER_LINEAR),
        source=canvas.source,
        keep=keep,
        section_keep=canvas.section_keep,
        to_canvas=canvas.to_canvas,
        from_canvas=np.linalg.inv(canvas.scale),
        applied=applied,
        smoothing_px=smoothness_um / work_um,
        max_shift_px=None if max_match_shift_um is None else max_match_shift_um / canvas.um_per_px,
    )
