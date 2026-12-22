"""Preprocessing steps a caller names, and the engines' shared numbers.

Each step is a callable of a :class:`~langslice.core.geometry.registration.RegistrationInputs`
that returns one (``register``'s *preprocess*), usable alone and in any order; none runs unless
a caller names it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from langslice.core.atlas.images import normalize_intensity
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import (
    MASK_THRESHOLD,
    Preprocess,
    RegistrationInputs,
    channels,
    collapsed,
    index_map,
    moving_scale,
    resampled,
)
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.core.sections.mask_shapes import grown
from langslice.engines.pixels import slide_level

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


def _kept(inputs: RegistrationInputs, count: int) -> list[bool]:
    """``keep_values`` for *count* channels, False past its end."""
    return list((*inputs.keep_values, *(False,) * count)[:count])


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
class RescaleMovingIntensity:
    """Each moving channel scaled to 0..1 by a high percentile of its
    nonzero pixels (:func:`~langslice.core.atlas.images.normalize_intensity`)
    inside the atlas brain (``labels`` above 0, on the moving grid) and the
    moving mask; every pixel counts where neither is given, and a channel
    ``keep_values`` keeps is left as it is."""

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* with the moving image rescaled."""
        values = channels(inputs.moving)
        region = np.ones(values.shape[:2], dtype=bool)
        if inputs.labels is not None:
            region &= _on_grid(inputs.labels, values.shape, "labels") > 0
        if inputs.moving_mask is not None:
            region &= _compared(inputs.moving_mask, values.shape, "moving_mask")
        kept = _kept(inputs, values.shape[-1])
        layers = [
            values[..., k] if kept[k] else normalize_intensity(values[..., k], region)
            for k in range(values.shape[-1])
        ]
        return replace(inputs, moving=inputs.moving.with_array(_stacked(layers)))


@dataclass(frozen=True)
class MaskMovingImage:
    """The moving pixels the moving mask leaves out set to 0, every channel
    (nothing without a moving mask). *keep_mask* False drops the moving mask
    after, so the fit compares those pixels as background, as STalign does
    with a section's damage."""

    keep_mask: bool = True

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* with the moving image masked."""
        if inputs.moving_mask is None:
            return inputs
        values = channels(inputs.moving)
        keep = _compared(inputs.moving_mask, values.shape, "moving_mask")
        layers = [
            np.where(keep, values[..., k], 0.0).astype(np.float32) for k in range(values.shape[-1])
        ]
        return replace(
            inputs,
            moving=inputs.moving.with_array(_stacked(layers)),
            moving_mask=inputs.moving_mask if self.keep_mask else None,
        )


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


LEFT_OUT_WARNING = 0.10
"""The share of a given fixed mask the footprint margin may leave out before a warning."""


@dataclass(frozen=True)
class FootprintMasks:
    """The masks from the atlas footprint (``labels`` not 0) on the images' one pixel grid (as
    :class:`ResampleToSpacing` leaves them): the fixed mask is the footprint widened by *margin_um*
    (narrowed by a given fixed mask); the moving mask is that footprint less the pixels a given
    moving mask leaves out, widened by *damage_margin_um*. ``ValueError`` when either is empty. The
    share of a given fixed mask's tissue the margin leaves out goes in
    ``report["fixed_mask_left_out"]`` (with the *margin_um* used), and over :data:`LEFT_OUT_WARNING`
    a warning names the setting to widen.
    """

    margin_um: float = 200.0
    damage_margin_um: float = 100.0

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* with the footprint masks."""
        fixed_values, _ = _one_grid(inputs, "FootprintMasks")
        if inputs.labels is None:
            raise ValueError("FootprintMasks needs the atlas's labels on the images' grid")
        shape = fixed_values.shape
        labels = _on_grid(inputs.labels, shape, "labels")
        step = float(np.mean(inputs.fixed.spacing))
        footprint = grown(labels != 0, self.margin_um / 1000.0 / step) > 0
        left_out = np.zeros(shape[:2], dtype=bool)
        if inputs.moving_mask is not None:
            left_out = ~_compared(inputs.moving_mask, shape, "moving_mask")
        damage = grown(left_out, self.damage_margin_um / 1000.0 / step) > 0
        fixed_mask, moving_mask = footprint.copy(), footprint & ~damage
        report = dict(inputs.report)
        if inputs.fixed_mask is not None:
            given = _compared(inputs.fixed_mask, shape, "fixed_mask")
            if given.any():
                share = round(float((given & ~footprint).sum() / given.sum()), 3)
                report["fixed_mask_left_out"] = {
                    "fraction": share,
                    "margin_um": round(float(self.margin_um), 1),
                }
                if share > LEFT_OUT_WARNING:
                    report["warnings"] = [
                        *report.get("warnings", []),
                        f"{share:.0%} of the given section mask lies beyond the atlas footprint "
                        f"widened by {self.margin_um:g} um and is left out of the fit; widen "
                        "margin_um (StainPreprocessing(margin_um=...) or "
                        "FootprintMasks(margin_um=...)) to include it",
                    ]
            fixed_mask &= given
        if not fixed_mask.any() or not moving_mask.any():
            raise ValueError("The fit masks are empty")
        return replace(inputs, fixed_mask=fixed_mask, moving_mask=moving_mask, report=report)


@dataclass(frozen=True)
class WindowFixedIntensity:
    """Each fixed channel stretched to 0..1 between its *percentiles* inside
    the fixed mask (every pixel without one), clipped; a channel
    ``keep_values`` keeps is read as 0..255 to 0..1 instead."""

    percentiles: tuple[float, float] = (1.0, 99.0)

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* with the fixed image windowed."""
        values = channels(inputs.fixed)
        region = np.ones(values.shape[:2], dtype=bool)
        if inputs.fixed_mask is not None:
            region = _compared(inputs.fixed_mask, values.shape, "fixed_mask")
        kept = _kept(inputs, values.shape[-1])
        layers = [
            (values[..., k] / 255.0).astype(np.float32)
            if kept[k]
            else _stretch(values[..., k], region, self.percentiles)
            for k in range(values.shape[-1])
        ]
        return replace(inputs, fixed=inputs.fixed.with_array(_stacked(layers)))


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
        kept = _kept(inputs, count)
        weights.insert(1, float(self.weight))
        metric.insert(1, metric[0])
        kept.insert(1, False)
        return replace(
            inputs,
            fixed=inputs.fixed.with_array(_stacked(fixed_layers)),
            moving=inputs.moving.with_array(_stacked(moving_layers)),
            weights=tuple(weights),
            metric=tuple(metric),
            keep_values=tuple(kept),
        )


@dataclass(frozen=True)
class StainPreprocessing:
    """LangSlice's stain-fit preparation: :attr:`steps`, run in order, the same as
    ``preprocess=StainPreprocessing().steps``: :class:`RescaleMovingIntensity`,
    :class:`MaskMovingImage`, :class:`ResampleToSpacing` (*spacing_um*), :class:`FootprintMasks`
    (*margin_um*, *damage_margin_um*), :class:`WindowFixedIntensity` (*percentiles*) and, with
    *edges*, :class:`EdgeChannel` (*edge_sigma_um*, *edge_weight*). It takes a section image as the
    fixed image, the atlas plane as the moving one, the atlas's region ids there (``labels``) and
    an affine initial transform. The distances are the adult mouse brain's; :meth:`scaled` gives
    them for a brain of another size.
    """

    spacing_um: float = 20.0
    margin_um: float = 200.0
    damage_margin_um: float = 100.0
    edges: bool = True
    edge_sigma_um: float = 30.0
    edge_weight: float = 1.0
    percentiles: tuple[float, float] = (1.0, 99.0)

    def scaled(self, scale: float) -> StainPreprocessing:
        """The same preparation with every anatomy-sized distance times
        *scale* (the atlas's brain size against the adult mouse brain's)."""
        return replace(
            self,
            spacing_um=self.spacing_um * scale,
            margin_um=self.margin_um * scale,
            damage_margin_um=self.damage_margin_um * scale,
            edge_sigma_um=self.edge_sigma_um * scale,
        )

    @property
    def steps(self) -> tuple[Preprocess, ...]:
        """The steps, in the order they run."""
        steps: tuple[Preprocess, ...] = (
            RescaleMovingIntensity(),
            MaskMovingImage(),
            ResampleToSpacing(self.spacing_um),
            FootprintMasks(self.margin_um, self.damage_margin_um),
            WindowFixedIntensity(self.percentiles),
        )
        if self.edges:
            return (*steps, EdgeChannel(self.edge_sigma_um, self.edge_weight))
        return steps

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* through :attr:`steps` (``ValueError`` from a step that
        cannot take them)."""
        for step in self.steps:
            inputs = step(inputs)
        return inputs


@dataclass(frozen=True)
class SlideTissueLevels:
    """The first fixed channel scaled so the slide reads 0 and the tissue 1: *slide* is the median
    of the image's border and *tissue* the median inside the atlas outline (``labels`` above 0 read
    through the initial transform, nearest pixel; the whole image's mean where it covers none),
    each given or measured. Every further fixed channel (a sparse image such as a cell density) is
    divided by its *top_percentile* inside that outline. ``ValueError`` when the slide and the
    tissue read alike, or a further channel holds nothing inside the outline.
    """

    slide: float | None = None
    tissue: float | None = None
    top_percentile: float = 99.0

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* with the fixed image on the slide and tissue levels."""
        values = channels(inputs.fixed)
        first = values[..., 0].astype(np.float64)
        outline = _outline(inputs)
        slide = slide_level(first) if self.slide is None else float(self.slide)
        if self.tissue is not None:
            tissue = float(self.tissue)
        else:
            tissue = float(np.median(first[outline])) if outline.any() else float(first.mean())
        if abs(tissue - slide) < LEVELS.same_level:
            raise ValueError(
                "the fixed image's tissue and slide read alike; give SlideTissueLevels its slide "
                "and tissue levels"
            )
        layers: list[np.ndarray] = [((first - slide) / (tissue - slide)).astype(np.float32)]
        for k in range(1, values.shape[-1]):
            layer = values[..., k]
            held = layer[outline] if outline.any() else layer.ravel()
            top = float(np.percentile(held, self.top_percentile))
            if top < LEVELS.least_top:
                raise ValueError(f"fixed channel {k} holds nothing inside the atlas outline")
            layers.append(layer / top)
        return replace(inputs, fixed=inputs.fixed.with_array(_stacked(layers)))


@dataclass(frozen=True)
class AreaAverage:
    """Each image area-averaged down (never up) to about its own pixel size, in micrometres of the
    moving image: the fixed image to *fixed_spacing_um* (its pixel taken through the initial
    transform at its centre), the moving image to *moving_spacing_um* (None leaves it), each on its
    own grid in its own space. The fixed mask is averaged with the fixed image, the moving mask
    with the moving image (each a weight), the labels take the nearest pixel.
    """

    fixed_spacing_um: float = 10.0
    moving_spacing_um: float | None = 50.0

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* on the averaged grids."""
        fixed, moving = inputs.fixed, inputs.moving
        initial = inputs.initial_transform or AffineTransform.identity(2)
        spacing = fixed.spacing
        step_um = moving_scale(initial, fixed) * float(np.sqrt(spacing[0] * spacing[1]))
        fixed_factor = self.fixed_spacing_um / step_um
        fixed_mask = inputs.fixed_mask
        if fixed_mask is not None:
            fixed_mask = _averaged(
                fixed.with_array(_weights(fixed_mask, fixed)), fixed_factor
            ).array
        held = replace(inputs, fixed=_averaged(fixed, fixed_factor), fixed_mask=fixed_mask)
        if self.moving_spacing_um is None:
            return held
        moving_factor = self.moving_spacing_um / float(np.min(moving.spacing))
        moving_mask = inputs.moving_mask
        if moving_mask is not None:
            weights = moving.with_array(_weights(moving_mask, moving))
            moving_mask = _averaged(weights, moving_factor).array
        labels = inputs.labels
        if labels is not None:
            labels = _nearest(labels, moving_factor)
        return replace(
            held,
            moving=_averaged(moving, moving_factor),
            moving_mask=moving_mask,
            labels=labels,
        )


@dataclass(frozen=True)
class SquaredDeviationChannel:
    """Each moving channel over its mean absolute value, and after them each one's squared
    deviation from its mean as a further channel (STalign's published recipe), float64."""

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* with the squared deviation channels."""
        values = channels(inputs.moving)
        scaled = [
            layer / max(float(np.mean(np.abs(layer))), LEVELS.least_scale)
            for layer in (
                np.ascontiguousarray(values[..., k], dtype=np.float64)
                for k in range(values.shape[-1])
            )
        ]
        deviations = [(layer - layer.mean()) ** 2 for layer in scaled]
        stacked = np.stack([*scaled, *deviations], axis=-1)
        return replace(inputs, moving=inputs.moving.with_array(stacked))


@dataclass(frozen=True)
class StalignPreprocessing:
    """STalign's preparation as ``langslice.engines.stalign`` runs it: :attr:`steps`, run in
    order, the same as ``preprocess=StalignPreprocessing().steps``: :class:`MaskMovingImage` (the
    moving mask's pixels set to 0 and the mask dropped, so a section's damage reads as background),
    :class:`SlideTissueLevels` (*slide*, *tissue*), :class:`AreaAverage` (*fixed_spacing_um*,
    *moving_spacing_um*) and :class:`SquaredDeviationChannel`. It takes a section image as the
    fixed image, the atlas plane as the moving one, the atlas's region ids there (``labels``) and
    the section's placement as the initial transform.
    """

    slide: float | None = None
    tissue: float | None = None
    fixed_spacing_um: float = 10.0
    moving_spacing_um: float = 50.0

    @property
    def steps(self) -> tuple[Preprocess, ...]:
        """The steps, in the order they run."""
        return (
            MaskMovingImage(keep_mask=False),
            SlideTissueLevels(self.slide, self.tissue),
            AreaAverage(self.fixed_spacing_um, self.moving_spacing_um),
            SquaredDeviationChannel(),
        )

    def __call__(self, inputs: RegistrationInputs) -> RegistrationInputs:
        """*inputs* through :attr:`steps` (``ValueError`` from a step that cannot take them)."""
        for step in self.steps:
            inputs = step(inputs)
        return inputs


@dataclass(frozen=True)
class _Levels:
    """The least gap between the slide and tissue levels, the least top level of a further fixed
    channel and the least mean a moving channel is divided by."""

    same_level: float = 1e-6
    least_top: float = 1.0
    least_scale: float = 1e-12


LEVELS = _Levels()


def _outline(inputs: RegistrationInputs) -> np.ndarray:
    """Bool on the fixed grid: where the atlas's labels, read through the initial transform, are
    above 0 (nowhere without labels)."""
    if inputs.labels is None:
        return np.zeros(inputs.fixed.shape, dtype=bool)
    labels = inputs.labels
    inside = labels.with_array((np.asarray(labels.array) > 0).astype(np.uint8))
    initial = inputs.initial_transform or AffineTransform.identity(2)
    return np.asarray(resampled(inside, initial, inputs.fixed, order=0)) > 0


def _weights(mask: Image | np.ndarray, image: Image) -> np.ndarray:
    """A mask on *image*'s grid as float32 weights."""
    return np.asarray(_on_grid(mask, image.shape, "mask"), dtype=np.float32)


def _averaged(image: Image, factor: float) -> Image:
    """*image* area-averaged down by *factor* (never up), on the grid that keeps each new pixel's
    centre over the pixels it averages, float32."""
    values = np.asarray(image.array, dtype=np.float32)
    if factor <= 1.0:
        return image.with_array(values)
    height, width = image.shape
    size = (max(1, round(width / factor)), max(1, round(height / factor)))
    scale = (width / size[0], height / size[1])
    if values.ndim == 2:
        down = cv2.resize(values, size, interpolation=cv2.INTER_AREA)
    else:
        down = np.stack(
            [
                cv2.resize(np.ascontiguousarray(values[..., k]), size, interpolation=cv2.INTER_AREA)
                for k in range(values.shape[-1])
            ],
            axis=-1,
        )
    return Image(down, image.affine @ _down_index(scale))


def _nearest(image: Image, factor: float) -> Image:
    """*image* on the grid :func:`_averaged` gives, each pixel the one nearest its centre."""
    if factor <= 1.0:
        return image
    height, width = image.shape
    size = (max(1, round(width / factor)), max(1, round(height / factor)))
    scale = (width / size[0], height / size[1])
    cols = np.clip(np.rint((np.arange(size[0]) + 0.5) * scale[0] - 0.5), 0, width - 1)
    rows = np.clip(np.rint((np.arange(size[1]) + 0.5) * scale[1] - 0.5), 0, height - 1)
    values = np.asarray(image.array)[rows.astype(int)][:, cols.astype(int)]
    return Image(values, image.affine @ _down_index(scale))


def _down_index(scale: tuple[float, float]) -> np.ndarray:
    """3x3: an averaged grid's index to the index of the grid it averages."""
    sx, sy = scale
    return np.array([[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]])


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
