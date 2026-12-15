"""The stain-fit preparation, an explicit preprocessing step, and the engines'
shared numbers.

:class:`StainPreparation` is what LangSlice's Elastix and FireANTs fits read
before they were open: it is never run unless a caller names it
(``preprocess=(StainPreparation(),)``). The engines' shared numbers are here
too: :data:`FIT_THREADS` (the CPU threads of a fit, fixed so a fit is the same
on every machine), :data:`RANDOM_SEED` and :data:`MUTUAL_INFORMATION_BINS`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from langslice.core.atlas.images import normalize_intensity
from langslice.core.fits.deformable.geometry import WorkingGrid, sample_native, warp_affine
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationInputs, channels, index_map
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.sections.mask_shapes import grown

MUTUAL_INFORMATION_BINS = 32


FIT_THREADS = 8


RANDOM_SEED = 20261002


MATCH_THRESHOLD = 0.5


def edge_image(image: np.ndarray, region: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gradient magnitude after a light Gaussian, scaled to [0, 1] inside *region*.

    The magnitude ignores which side of an edge is brighter, so a fluorescent
    section (bright tissue), a brightfield one (dark tissue) and the atlas
    image all show the same pial surface, ventricle walls, fibre-tract and
    layer boundaries, whatever their intensities do region by region.
    """
    smooth = cv2.GaussianBlur(np.asarray(image, dtype=np.float32), (0, 0), max(sigma_px, 0.5))
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    values = magnitude[region] if region.any() else magnitude.ravel()
    top = float(np.percentile(values, 99.0)) if values.size else 0.0
    if top <= 0:
        return np.zeros(magnitude.shape, dtype=np.float32)
    return np.clip(magnitude / top, 0.0, 1.0).astype(np.float32)


def _stretch(gray: np.ndarray, mask: np.ndarray, percentiles: tuple[float, float]) -> np.ndarray:
    values = gray[mask] if mask.any() else gray.ravel()
    lo, hi = np.percentile(values, percentiles)
    return np.clip((gray - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)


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


@dataclass(frozen=True)
class StainPreparation:
    """The stain-fit preparation as one step: a single-channel fixed image on
    an axis-aligned grid in millimetres (a section image), the moving image
    on the atlas plane, the atlas's region ids there (``labels``) and an
    affine initial transform in; out, both on one working grid of about
    *spacing_um* (never finer than the fixed image), ready for a method:

    - the fixed image area-averaged onto the working grid and stretched to
      0..1 between the *percentiles* of the placed atlas footprint;
    - the moving image scaled to 0..1 by a high percentile inside the atlas,
      the moving mask's left-out pixels blanked, then placed on the grid;
    - the masks: the fixed mask is the placed atlas footprint widened by
      *margin_um* (narrowed by a given fixed mask's weights of 0.5 and over,
      a section mask on the fixed image's grid); the moving mask is that
      footprint less the moving mask's left-out pixels widened by
      *damage_margin_um*;
    - with *edges*, a second channel on each side after the first: the
      gradient magnitude after a Gaussian of *edge_sigma_um*
      (:func:`edge_image`), the left-out atlas filled from its surroundings
      first, at weight 1 and the first channel's metric;
    - every further channel (``register``'s *channels*) placed and stretched
      as the first, or, where ``keep_values`` says so, the section's 0..255
      read as 0..1 and the atlas image's own values kept.

    The distances are the adult mouse brain's; :meth:`scaled` gives them for
    a brain of another size. The output's moving image lies on the working
    grid placed in the moving space, so a method reads it there unresampled.
    """

    spacing_um: float = 20.0
    margin_um: float = 200.0
    damage_margin_um: float = 100.0
    edges: bool = True
    edge_sigma_um: float = 30.0
    percentiles: tuple[float, float] = (1.0, 99.0)

    def scaled(self, scale: float) -> StainPreparation:
        """The same step with every anatomy-sized distance times *scale* (the
        atlas's brain size against the adult mouse brain's)."""
        return replace(
            self,
            spacing_um=self.spacing_um * scale,
            margin_um=self.margin_um * scale,
            damage_margin_um=self.damage_margin_um * scale,
            edge_sigma_um=self.edge_sigma_um * scale,
        )

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* prepared (``ValueError`` for inputs it cannot prepare)."""
        fixed, moving, labels = inputs.fixed, inputs.moving, inputs.labels
        if labels is None:
            raise ValueError("StainPreparation needs the atlas's labels on the moving grid")
        spacing = fixed.spacing
        if fixed.dimension != 2 or abs(spacing[0] - spacing[1]) > (1e-9 * spacing[0]):
            raise ValueError("StainPreparation takes a 2-D image on a square-pixel grid")
        fixed_values, moving_values = channels(fixed), channels(moving)
        count = fixed_values.shape[-1]
        if moving_values.shape[-1] != count:
            raise ValueError("the fixed and moving images have different channel counts")
        kept = (*inputs.keep_values, *(False,) * count)[:count]
        mm_per_px = float(spacing[0])
        size = fixed.size
        grid = WorkingGrid.for_section((size[0], size[1]), mm_per_px, self.spacing_um / 1000.0)
        origin = np.asarray(grid.origin_mm) + fixed.origin
        working = Image.grid((grid.size[1], grid.size[0]), _grid_affine(grid, origin))
        initial = inputs.initial_transform or AffineTransform.identity(2)
        to_native = index_map(moving, initial, working)
        if to_native is None:
            raise ValueError("StainPreparation reads the moving image through an affine")
        native_labels = _on_grid(labels, moving.shape, "labels")
        height, width = grid.size[1], grid.size[0]
        yy, xx = np.indices((height, width), dtype=np.float64)
        coords = np.stack(
            [to_native[k, 0] * xx + to_native[k, 1] * yy + to_native[k, 2] for k in range(2)], -1
        )
        current = sample_native(native_labels, coords)
        step = float(np.mean(grid.spacing_mm))
        left_out = None
        if inputs.moving_mask is not None:
            left_out = ~_on_grid(inputs.moving_mask, moving.shape, "moving_mask").astype(bool)
        left_out_w = (
            np.zeros(current.shape, dtype=bool)
            if left_out is None
            else sample_native(left_out, coords)
        )
        keep = np.ones(native_labels.shape, bool) if left_out is None else ~left_out
        to_working = np.linalg.inv(to_native)

        def placed_channel(k: int) -> np.ndarray:
            native = moving_values[..., k]
            if not kept[k]:
                native = normalize_intensity(native, (native_labels > 0) & keep)
            native = np.where(keep, native, 0.0).astype(np.float32)
            return warp_affine(native, to_working, grid.size)

        placed = placed_channel(0)
        footprint = grown(current != 0, self.margin_um / 1000.0 / step) > 0
        damage = grown(left_out_w, self.damage_margin_um / 1000.0 / step) > 0
        fixed_mask, moving_mask = footprint.copy(), footprint & ~damage

        def fixed_channel(k: int) -> np.ndarray:
            gray = grid.to_working(np.ascontiguousarray(fixed_values[..., k]))
            if kept[k]:
                return (gray / 255.0).astype(np.float32)
            return _stretch(gray, footprint, self.percentiles)

        stretched = fixed_channel(0)
        if inputs.fixed_mask is not None:
            mask_weights = _on_grid(inputs.fixed_mask, fixed.shape, "fixed_mask").astype(np.float32)
            fixed_mask &= grid.to_working(mask_weights) >= MATCH_THRESHOLD
        if not fixed_mask.any() or not moving_mask.any():
            raise ValueError("The fit masks are empty")
        fixed_layers, moving_layers = [stretched], [placed]
        weights = list(inputs.weights or (1.0,) * count)
        metric = list(inputs.metric or (None,) * count)
        if self.edges:
            sigma_px = self.edge_sigma_um / 1000.0 / step
            source = placed
            if left_out_w.any():
                source = _fill_from_surroundings(placed, grown(left_out_w, 1.0) > 0)
            fixed_layers.append(edge_image(stretched, fixed_mask, sigma_px))
            moving_layers.append(edge_image(source, moving_mask, sigma_px))
            weights.insert(1, 1.0)
            metric.insert(1, metric[0])
        for k in range(1, count):
            fixed_layers.append(fixed_channel(k))
            moving_layers.append(placed_channel(k))
        on_moving = moving.affine @ to_native
        return RegistrationInputs(
            fixed=working.with_array(_stacked(fixed_layers)),
            moving=Image(_stacked(moving_layers), on_moving),
            initial_transform=inputs.initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            labels=Image(current, on_moving),
            weights=tuple(weights),
            metric=tuple(metric),
            keep_values=(),
        )


def _grid_affine(grid: WorkingGrid, origin: np.ndarray) -> np.ndarray:
    sx, sy = grid.spacing_mm
    return np.array([[sx, 0.0, origin[0]], [0.0, sy, origin[1]], [0.0, 0.0, 1.0]])


def _stacked(layers: list[np.ndarray]) -> np.ndarray:
    """One layer as it is, several as channels, float32."""
    if len(layers) == 1:
        return np.ascontiguousarray(layers[0], dtype=np.float32)
    return np.ascontiguousarray(np.stack(layers, axis=-1), dtype=np.float32)
