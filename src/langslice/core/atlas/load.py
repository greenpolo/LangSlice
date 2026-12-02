import contextlib
import importlib
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, cast

import numpy as np
from PIL import Image

from langslice.core.space import (
    Plane,
    atlas_space_context,
    shown_transposed,
    slice_axis_index,
)

DEFAULT_ATLAS_NAME = "allen_mouse_25um"


class _AtlasLike(Protocol):
    atlas_name: str
    orientation: str
    template: np.ndarray
    annotation: np.ndarray
    resolution: Sequence[float]
    metadata: dict[str, object]


BrainGlobeAtlas = _AtlasLike


def canonicalize_atlas_name(name: str) -> str:
    """An atlas identifier stripped; empty is :data:`DEFAULT_ATLAS_NAME`."""
    return name.strip() or DEFAULT_ATLAS_NAME


@lru_cache(maxsize=64)
def load_atlas(name: str) -> BrainGlobeAtlas:
    """Load and cache a BrainGlobe atlas. First call downloads if needed.

    The cache is generous so a session that moves across many atlases (the
    per-age developmental ones) does not reload them.
    """
    atlas_name = canonicalize_atlas_name(name)
    skip_latest = os.environ.get("LANGSLICE_ATLAS_SKIP_LATEST_CHECK") not in (None, "", "0")
    try:
        module = importlib.import_module("brainglobe_atlasapi")
        if skip_latest:
            from brainglobe_atlasapi import config as bg_config

            bg_dir = bg_config.get_brainglobe_dir()
            if not (
                list(bg_dir.glob(f"{atlas_name}_v*"))
                or list(bg_dir.glob(f"brainglobe-atlasapi/atlases/{atlas_name}/*/manifest.json"))
            ):
                raise FileNotFoundError(
                    f"atlas not present in local cache {bg_dir} "
                    f"(offline mode; GIN download skipped)"
                )
        brain_globe_atlas = cast(Callable[..., BrainGlobeAtlas], module.BrainGlobeAtlas)
        with contextlib.redirect_stdout(sys.stderr):
            atlas = (
                brain_globe_atlas(atlas_name, check_latest=False)
                if skip_latest
                else brain_globe_atlas(atlas_name)
            )
    except Exception as exc:
        raise ValueError(f"Atlas '{atlas_name}' not found or failed to load: {exc}") from exc
    return atlas


def _resolution_mm_for_plane(atlas: _AtlasLike, plane: Plane) -> float:
    context = atlas_space_context(atlas)
    axis = slice_axis_index(context, plane)
    return context.resolution_um[axis] / 1000.0


def _n_slices_for_plane(atlas: _AtlasLike, plane: Plane) -> int:
    context = atlas_space_context(atlas)
    axis = slice_axis_index(context, plane)
    return context.shape[axis]


@dataclass(frozen=True)
class VoxelPlaneRule:
    """When a plane is read straight off the voxel grid.

    The plane a position names is ``position_mm / resolution`` along the
    normal axis, continuous, whatever the cutting angles
    (:func:`plane_normal_index`). A plane with both angles exactly zero whose
    index is within ``tolerance_voxels`` of a whole number lies on a voxel
    plane, and its pixels are that voxel plane's, read with
    :func:`numpy.take`; every other plane is sampled
    (:mod:`langslice.core.geometry.oblique`: an image interpolated, the
    annotation by nearest label). The tolerance only absorbs floating point
    (``0.15 / 0.05`` is not exactly 3): a millionth of a voxel moves an
    interpolated image by about a millionth of the difference between two
    neighbouring voxel planes, below what a float32 holds, so the exact read
    and the sampled one meet without a step.
    """

    tolerance_voxels: float = 1e-6


VOXEL_PLANE_RULE = VoxelPlaneRule()


def plane_normal_index(
    atlas: _AtlasLike,
    position_mm: float,
    plane: Plane = "coronal",
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> float:
    """The index along the slice-normal axis of the plane *position_mm* names:
    ``position_mm / resolution``, continuous, the same at every cutting angle.

    ``ValueError`` for a flat plane (both angles zero) whose nearest voxel
    plane is outside the volume. A tilted plane is not checked: where it
    leaves the volume it reads zero.
    """
    index = position_mm / _resolution_mm_for_plane(atlas, plane)
    if pitch_deg or yaw_deg:
        return index
    n_slices = _n_slices_for_plane(atlas, plane)
    nearest = int(round(index))
    if nearest < 0 or nearest >= n_slices:
        _, max_pos = get_position_range_mm(atlas, plane=plane)
        raise ValueError(
            f"Position {position_mm:.3f}mm (plane={plane}) maps to index {nearest}, "
            f"out of range [0, {n_slices - 1}]. "
            f"Valid range for '{atlas.atlas_name}': 0.0mm to {max_pos:.3f}mm"
        )
    return index


def voxel_plane_index(
    atlas: _AtlasLike,
    position_mm: float,
    plane: Plane = "coronal",
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> int | None:
    """The voxel plane the plane at *position_mm* lies on, or None when it
    lies on none and is sampled (:class:`VoxelPlaneRule`, the one place that
    decides). ``ValueError`` as :func:`plane_normal_index`."""
    index = plane_normal_index(atlas, position_mm, plane, pitch_deg, yaw_deg)
    if pitch_deg or yaw_deg:
        return None
    nearest = int(round(index))
    return nearest if abs(index - nearest) <= VOXEL_PLANE_RULE.tolerance_voxels else None


def voxel_plane(volume: np.ndarray, atlas: _AtlasLike, index: int, plane: Plane) -> np.ndarray:
    """Voxel plane *index* of *volume* (on the atlas's grid) along *plane*'s
    normal axis, oriented for display."""
    axis = slice_axis_index(atlas_space_context(atlas), plane)
    return orient_slice_for_display(np.asarray(np.take(volume, index, axis=axis)), plane)


def get_position_range_mm(atlas: _AtlasLike, *, plane: Plane = "coronal") -> tuple[float, float]:
    """Return (min_mm, max_mm) along the given slicing plane's normal axis."""
    res_mm = _resolution_mm_for_plane(atlas, plane)
    n_slices = _n_slices_for_plane(atlas, plane)
    return 0.0, (n_slices - 1) * res_mm


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize array to uint8 [0, 255]."""
    if arr.size == 0:
        return arr.astype(np.uint8)

    arr_float = arr.astype(np.float32, copy=False)
    max_val = float(np.max(arr_float))
    if max_val <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr_float / max_val) * 255.0, 0, 255).astype(np.uint8)


def orient_slice_for_display(slice_2d: np.ndarray, plane: Plane) -> np.ndarray:
    """Orient atlas slices for visual comparison with histology images.

    A sagittal slice has its in-plane axes exchanged so the AP axis lies
    across the image (:func:`langslice.core.space.shown_transposed`); a
    coronal and a horizontal slice keep the midline down the image.
    """
    if shown_transposed(plane):
        return np.swapaxes(slice_2d, 0, 1)
    return slice_2d


def get_reference_slice(
    atlas: _AtlasLike,
    position_mm: float,
    *,
    plane: Plane = "coronal",
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> Image.Image:
    """The template on the plane at *position_mm* as a grayscale PIL image,
    stretched to its own brightest value.

    A plane on a voxel plane is read off the grid; any other is resliced with
    a cubic spline (:class:`VoxelPlaneRule`). A resliced plane that touches no
    template voxel above zero (its linear reslice is zero everywhere) is
    black, as the empty voxel planes around it are: the spline leaves rounding
    noise there, which the stretch would otherwise show at full brightness.
    """
    index = voxel_plane_index(atlas, position_mm, plane, pitch_deg, yaw_deg)
    if index is None:
        from langslice.core.geometry.oblique import sample_oblique_plane

        values = sample_oblique_plane(
            atlas, position_mm, plane, pitch_deg, yaw_deg, volume="template", order=3
        )
        touched = sample_oblique_plane(
            atlas, position_mm, plane, pitch_deg, yaw_deg, volume="template", order=1
        )
        if not (touched > 0).any():
            values = np.zeros_like(values)
    else:
        values = voxel_plane(np.asarray(atlas.template), atlas, index, plane)
    return Image.fromarray(_normalize_to_uint8(values), mode="L")


def get_root_mask(
    atlas: _AtlasLike,
    position_mm: float,
    target_size: tuple[int, int],
    *,
    plane: Plane = "coronal",
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Binary tissue silhouette of the atlas at *position_mm*, at *target_size*.

    Pixels with a non-zero annotation id are opaque (255), the out-of-tissue
    background (annotation == 0) transparent (0). Resized NEAREST so the mask
    stays binary — bilinear interpolation would leave a halo around the brain
    silhouette.

    Args:
        atlas: BrainGlobe-style atlas exposing ``.annotation``.
        position_mm: AP/ML/DV position (per *plane*) at which to slice.
        target_size: ``(width, height)`` of the desired mask.
        plane: Slicing plane, resolved the same way as every other accessor
            here so the slab axis lines up across the pipeline.
        pitch_deg, yaw_deg: Cutting angles. A plane off the voxel planes
            (:class:`VoxelPlaneRule`) is sampled by nearest label
            (:func:`langslice.core.geometry.oblique.sample_oblique_annotation`),
            the plane every picture of the section shows.
    """
    index = voxel_plane_index(atlas, position_mm, plane, pitch_deg, yaw_deg)
    if index is None:
        from langslice.core.geometry.oblique import sample_oblique_annotation

        labels = sample_oblique_annotation(atlas, position_mm, plane, pitch_deg, yaw_deg)
    else:
        labels = voxel_plane(np.asarray(atlas.annotation), atlas, index, plane)
    mask = (labels != 0).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L").resize(
        target_size, resample=Image.Resampling.NEAREST
    )
    return np.asarray(mask_img, dtype=np.uint8)
