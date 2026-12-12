"""Where regions begin and end along the slicing axis: :func:`region_extents`.

A plane at cutting angles ``(pitch, yaw)`` holds a voxel at exactly one
position (the stack's convention, :mod:`langslice.core.atlas.planes`), and
that position is a linear function of the voxel's place. A region's extent at
those angles is the least and greatest position over its voxels: the first
and last plane, in the stack's positions, that cuts it. A region entry with a
side (``"HF:left"``) counts only that hemisphere's voxels, so the two sides'
extents differ by what the yaw (or a tilt across the midline) does to them.

An atlas's labels hold stray voxels far from their region (a few cortex
voxels at the back of the hindbrain), so the extent is read from the planes
the region really fills: the voxels are counted per plane (one voxel deep),
and a plane counts when it holds at least :data:`EXTENT.share` of the
region's fullest plane; the extent runs from the first such plane to the
last.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, plane_axes
from langslice.core.atlas.regions import RegionSet
from langslice.core.atlas.sampling import compact_annotation
from langslice.core.space import Plane, atlas_space_context


@dataclass(frozen=True)
class ExtentSettings:
    """How a region's extent leaves out stray voxels: a plane one voxel deep
    counts when it holds at least *share* of the fullest plane's voxels."""

    share: float = 0.01


EXTENT = ExtentSettings()


@dataclass(frozen=True)
class RegionExtent:
    """One region entry's extent: the positions (atlas millimetres along the
    slicing axis) of the first and last plane that cuts it at the angles
    asked, ``first_mm <= last_mm``, and how many voxels it has."""

    name: str
    first_mm: float
    last_mm: float
    voxels: int


def region_extents(
    atlas: Any,
    plane: Plane,
    regions: RegionSet,
    *,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> list[RegionExtent]:
    """The extent of each entry of *regions* at cutting angles *pitch_deg* and
    *yaw_deg* (module text), in entry order. An entry with no voxels has
    ``nan`` positions."""
    ids, indices = compact_annotation(atlas)
    context = atlas_space_context(atlas)
    resolution = np.asarray(context.resolution_um, dtype=np.float64)
    normal = plane_axes(atlas, plane)[0]
    far_mm = (context.shape[normal] - 1) * resolution[normal] / 1000.0
    at_zero = AtlasPlanes.at(atlas, plane, 0.0, pitch_deg, yaw_deg)
    at_far = AtlasPlanes.at(atlas, plane, far_mm, pitch_deg, yaw_deg)
    found: list[RegionExtent] = []
    held = np.asarray(indices)
    for region in regions.entries:
        wanted = np.isin(np.asarray(ids), region.ids)
        voxels = np.nonzero(wanted[held])
        coords = np.stack(voxels).astype(np.float64)
        if region.side is not None and coords.shape[1]:
            left = at_zero.left_of_voxels(coords)
            coords = coords[:, left if region.side == "left" else ~left]
        if not coords.shape[1]:
            found.append(RegionExtent(region.entry, float("nan"), float("nan"), 0))
            continue
        points = coords.T * resolution
        off_zero = at_zero.onto_plane(points)[1]
        off_far = at_far.onto_plane(points)[1]
        positions = far_mm * off_zero / (off_zero - off_far)
        first, last = _filled(positions, float(resolution[normal]) / 1000.0)
        found.append(RegionExtent(region.entry, first, last, coords.shape[1]))
    return found


def _filled(positions: np.ndarray, step_mm: float) -> tuple[float, float]:
    """The first and last position of the planes (*step_mm* deep) that hold
    at least :data:`EXTENT` ``.share`` of the fullest plane's voxels."""
    low = float(positions.min())
    bins = np.floor((positions - low) / step_mm).astype(np.int64)
    counts = np.bincount(bins)
    kept = np.nonzero(counts >= EXTENT.share * counts.max())[0]
    inside = (bins >= kept[0]) & (bins <= kept[-1])
    return float(positions[inside].min()), float(positions[inside].max())
