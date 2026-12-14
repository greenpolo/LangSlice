"""The images and masks a stain fit reads, shared by FireANTs and Elastix.

:func:`prepare_fit` puts the section's stain image and the placed atlas image
(:func:`placed_atlas_image`: the atlas image on the native plane, excluded
regions blanked there, then placed on the section's working grid) on one
working grid, with their masks, edge channels and a taper around a restricted
fit's neighbourhood, as a
:class:`~langslice.core.fits.deformable.building.PreparedFit`. The engines'
shared numbers are here too: :data:`FIT_THREADS` (the CPU threads of a fit,
fixed so a fit is the same on every machine), :data:`RANDOM_SEED` and
:data:`MUTUAL_INFORMATION_BINS`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from langslice.core.atlas.brain_size import brain_scale
from langslice.core.atlas.images import normalize_intensity
from langslice.core.atlas.regions import RegionSet, sides_for, ventricle_ids
from langslice.core.fits.deformable.building import (
    EngineInputs,
    FitChannel,
    PreparedFit,
    atlas_record,
    on_section,
    placed_atlas,
    previous_offset,
    remap,
)
from langslice.core.fits.deformable.geometry import (
    Placement,
    sample_native,
    warp_affine,
)
from langslice.core.fits.deformable.masks import (
    EM_MATCH_THRESHOLD,
    dilate,
    footprint_masks,
)
from langslice.core.fits.deformable.record import (
    DeformableRecord,
)
from langslice.core.fits.deformable.settings import (
    CORRELATION_RADIUS_UM,
    EDGE_CHANNEL_WEIGHT,
    EDGE_SIGMA_UM,
    FitSettings,
)

if TYPE_CHECKING:
    from langslice.engines._shared.channels import Channel

MUTUAL_INFORMATION_BINS = 32


FIT_THREADS = 8


RANDOM_SEED = 20261002


STAIN_PERCENTILES = (1.0, 99.0)


RESTRICTED_TAPER_MM = 0.3


def _gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32)


def _normalize_stain(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = gray[mask] if mask.any() else gray.ravel()
    lo, hi = np.percentile(values, STAIN_PERCENTILES)
    return np.clip((gray - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)


def edge_image(image: np.ndarray, region: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gradient magnitude after a light Gaussian, scaled to [0, 1] inside *region*.

    The edge channel of a stain fit. The magnitude ignores which side of an
    edge is brighter, so a fluorescent section (bright tissue), a brightfield
    one (dark tissue) and the atlas image all show the same pial surface,
    ventricle walls, fibre-tract and layer boundaries, whatever their
    intensities do region by region.
    """
    smooth = cv2.GaussianBlur(np.asarray(image, dtype=np.float32), (0, 0), max(sigma_px, 0.5))
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    values = magnitude[region] if region.any() else magnitude.ravel()
    top = float(np.percentile(values, STAIN_PERCENTILES[1])) if values.size else 0.0
    if top <= 0:
        return np.zeros(magnitude.shape, dtype=np.float32)
    return np.clip(magnitude / top, 0.0, 1.0).astype(np.float32)


def _fill_from_surroundings(image: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """*image* with *hole* filled by OpenCV's Telea inpainting (no step at its rim)."""
    top = float(image.max()) or 1.0
    scaled = np.clip(image / top * 255.0, 0, 255).astype(np.uint8)
    filled = cv2.inpaint(scaled, hole.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return np.where(hole, filled.astype(np.float32) / 255.0 * top, image).astype(np.float32)


def prepare_fit(
    section_image: Image.Image,
    atlas: Any,
    placement: Placement,
    settings: FitSettings,
    *,
    previous: DeformableRecord | None = None,
    section_weights: np.ndarray | None = None,
    atlas_excluded: np.ndarray | None = None,
    channels: Sequence[tuple[Channel, Image.Image]] = (),
) -> PreparedFit:
    """Build the working-grid images and masks for one candidate.

    *section_image* is the section on the grid *placement* refers to. With
    *previous*, this is the next step of a sequential fit: the atlas starts where *previous*
    left it and the result composes onto it. *section_weights* (float, the
    section grid's ``(H, W)``: a section mask's EM weights,
    :func:`langslice.core.sections.masks.section_weights`) are thresholded at
    :data:`~langslice.core.fits.deformable.masks.EM_MATCH_THRESHOLD` and ANDed
    into the fixed mask; None compares every pixel
    the footprint covers. *atlas_excluded* (bool, the native atlas plane's
    ``(rows, cols)``: pixels a script painted out of the atlas) is left out
    as the excluded regions are, their margin and all. *channels* are pairs
    the fit compares besides its first, each with its section image on the
    grid *placement* refers to: both prepared as the first pair is.
    """
    width, height = section_image.size
    if settings.section_image != "stain" or settings.labels != "none":
        raise ValueError("A fit takes the section's stain image and no label channels")
    scale = brain_scale(atlas)
    grid, native, working_coords, current, footprint = placed_atlas(
        atlas, placement, (width, height), settings.detail, previous, scale
    )
    spacing = float(np.mean(grid.spacing_mm))
    atlas_to_working = grid.section_to_working @ placement.atlas_to_section
    excluding = RegionSet.of(atlas, settings.exclude)
    choosing = RegionSet.of(atlas, settings.structures)
    sides = sides_for(
        (*settings.exclude, *settings.structures), placement.on(atlas), placement.atlas_to_section
    )
    excluded = excluding.whole_ids
    excluded_native = excluding.mask(native, sides) if settings.exclude else None
    if atlas_excluded is not None:
        painted = np.asarray(atlas_excluded, dtype=bool)
        if painted.shape != np.shape(native):
            raise ValueError(
                f"the atlas mask is {painted.shape}; the native plane is {np.shape(native)}"
            )
        excluded_native = painted if excluded_native is None else excluded_native | painted
    ventricles = ventricle_ids(atlas)
    offset = previous_offset(grid, previous)
    excluded_w = (
        sample_native(excluded_native, working_coords)
        if excluded_native is not None
        else np.zeros(current.shape, dtype=bool)
    )
    moving = placed_atlas_image(
        settings.atlas_image,
        native,
        placement.on(atlas),
        atlas_to_working,
        grid.size,
        excluded_native,
    )
    if offset is not None:
        moving = remap(moving, offset)
    fixed = _normalize_stain(grid.to_working(_gray(section_image)), footprint)

    kept = (current != 0) & ~excluded_w
    masks = footprint_masks(current, excluded_w, spacing, scale)
    fixed_mask, moving_mask = masks.fixed.copy(), masks.moving.copy()

    details: dict[str, Any] = {}
    step_weight: np.ndarray | None = None
    if settings.structures:
        chosen = choosing.mask(native, sides)
        in_reach = sample_native(chosen, working_coords) & kept
        if not in_reach.any():
            raise ValueError("None of the chosen structures is present at this placement")
        neighbourhood = dilate(in_reach, settings.neighbourhood_um / 1000.0 / spacing)
        fixed_mask &= neighbourhood
        moving_mask &= neighbourhood
        details["structures"] = sorted(choosing.roots)
        details["neighbourhood_um"] = settings.neighbourhood_um
        taper_mm = RESTRICTED_TAPER_MM * scale
        step_weight = _taper_weight(
            in_reach, spacing, settings.neighbourhood_um / 1000.0, (width, height), taper_mm
        )
        details["taper_um"] = [
            settings.neighbourhood_um,
            settings.neighbourhood_um + taper_mm * 1000.0,
        ]
    if section_weights is not None:
        weights = np.asarray(section_weights, dtype=np.float32)
        if weights.shape != (height, width):
            raise ValueError(
                f"section_weights is the section grid's (H, W) = ({height}, "
                f"{width}); got {weights.shape}"
            )
        fixed_mask &= grid.to_working(weights) >= EM_MATCH_THRESHOLD
        details["section_mask"] = "weights thresholded at 0.5"

    if not fixed_mask.any() or not moving_mask.any():
        raise ValueError("The fit masks are empty")

    fixed_edges = moving_edges = None
    if settings.stain_edges:
        sigma_um = EDGE_SIGMA_UM * scale
        sigma_px = sigma_um / 1000.0 / spacing
        fixed_edges = edge_image(fixed, fixed_mask, sigma_px)
        source = moving
        if excluded_w.any():
            source = _fill_from_surroundings(moving, dilate(excluded_w, 1.0))
        moving_edges = edge_image(source, moving_mask, sigma_px)
        details["edge_channel"] = {"sigma_um": sigma_um, "weight": EDGE_CHANNEL_WEIGHT}

    extra = []
    for channel, image in channels:
        if image.size != (width, height):
            raise ValueError(
                f"channel {channel.section_image!r} is {image.size}; the section is "
                f"{(width, height)}"
            )
        channel_moving = placed_atlas_image(
            channel.atlas_image,
            native,
            placement.on(atlas),
            atlas_to_working,
            grid.size,
            excluded_native,
            normalized=channel.normalize,
        )
        if offset is not None:
            channel_moving = remap(channel_moving, offset)
        extra.append(
            FitChannel(
                section_image=channel.section_image,
                atlas_image=channel.atlas_image,
                fixed=np.ascontiguousarray(
                    _normalize_stain(grid.to_working(_gray(image)), footprint)
                    if channel.normalize
                    else grid.to_working(_gray(image)) / 255.0,
                    dtype=np.float32,
                ),
                moving=np.ascontiguousarray(channel_moving, dtype=np.float32),
                weight=float(channel.weight),
                metric=channel.metric,
            )
        )
    if extra:
        details["channels"] = [channel.payload() for channel, _image in channels]

    inputs = EngineInputs(
        fixed=np.ascontiguousarray(fixed, dtype=np.float32),
        moving=np.ascontiguousarray(moving, dtype=np.float32),
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
        spacing_mm=grid.spacing_mm,
        origin_mm=grid.origin_mm,
        fixed_edges=fixed_edges,
        moving_edges=moving_edges,
        edge_weight=EDGE_CHANNEL_WEIGHT if fixed_edges is not None else 0.0,
        correlation_radius_px=max(1, round(CORRELATION_RADIUS_UM * scale / 1000.0 / spacing)),
        brain_scale=scale,
        channels=tuple(extra),
    )
    return PreparedFit(
        settings=settings,
        placement=placement,
        grid=grid,
        inputs=inputs,
        native=native,
        footprint=on_section(footprint, (width, height)),
        excluded=excluded,
        ventricles=ventricles,
        atlas_meta=atlas_record(atlas, placement, native),
        previous=previous,
        details=details,
        excluded_mask=excluded_native,
        step_weight=step_weight,
        brain_scale=scale,
        working_native_xy=working_coords,
    )


def _taper_weight(
    region: np.ndarray,
    spacing_mm: float,
    neighbourhood_mm: float,
    section_size: tuple[int, int],
    taper_mm: float = RESTRICTED_TAPER_MM,
) -> np.ndarray:
    """1 within *neighbourhood_mm* of *region* (working grid), a raised cosine to 0
    over *taper_mm* beyond, on the section grid."""
    distance = np.asarray(ndi.distance_transform_edt(~region), dtype=np.float64) * spacing_mm
    t = np.clip((distance - neighbourhood_mm) / taper_mm, 0.0, 1.0)
    weight = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    return cv2.resize(weight, section_size, interpolation=cv2.INTER_LINEAR)


def placed_atlas_image(
    kind: str,
    labels: np.ndarray,
    plane: Any,
    atlas_to_working: np.ndarray,
    working_size: tuple[int, int],
    excluded: np.ndarray | None,
    *,
    normalized: bool = True,
) -> np.ndarray:
    """The moving image on the working grid, excluded regions blanked first.

    *plane* is the placed atlas plane (``Placement.on(atlas)``), *labels* its
    annotation on the native grid; *excluded* is the native-plane mask of
    excluded pixels (a one-sided exclusion covers one half of its region), or
    None. *normalized* stretches the image's range in the kept brain to 0 to
    1; without it the image keeps its own values.
    """
    keep = ~excluded if excluded is not None else np.ones(labels.shape, bool)
    native = np.asarray(plane.sample(kind), dtype=np.float32)
    if normalized:
        native = normalize_intensity(native, (labels > 0) & keep)
    native = np.where(keep, native, 0.0).astype(np.float32)
    return warp_affine(native, atlas_to_working, working_size)
