"""How big an atlas's brain is next to the adult mouse's: one factor per atlas."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from langslice.core.atlas.disk_cache import cached_volume

REFERENCE_VOLUME_MM3 = 505.4
SCALE_STEP = 0.05
SAMPLE_UM = 100.0

_scales: dict[tuple[Any, ...], float] = {}


def annotated_volume_mm3(annotation: Any, resolution_um: Any) -> float:
    """Cubic millimetres of the non-zero voxels of *annotation*, sampled every ``SAMPLE_UM``."""
    resolution = np.asarray(resolution_um, dtype=np.float64)
    steps = [max(1, int(SAMPLE_UM // float(r))) for r in resolution]
    sampled = np.asarray(annotation)[tuple(slice(None, None, k) for k in steps)]
    voxel_mm3 = float(np.prod(resolution * np.asarray(steps) / 1000.0))
    return float(np.count_nonzero(sampled)) * voxel_mm3


def brain_volume_mm3(atlas: Any) -> float:
    """*atlas*'s annotated volume, kept in the atlas disk cache once measured."""
    measured = cached_volume(
        atlas,
        "brain_volume_mm3",
        lambda: np.array(
            [annotated_volume_mm3(atlas.annotation, atlas.resolution)], dtype=np.float64
        ),
    )
    return float(measured[0])


def scale_for_volume(volume_mm3: float) -> float:
    """Cube root of *volume_mm3* over :data:`REFERENCE_VOLUME_MM3`, to the nearest step."""
    if not math.isfinite(volume_mm3) or volume_mm3 <= 0:
        raise ValueError(f"An atlas brain volume must be positive, got {volume_mm3!r}")
    ratio = (volume_mm3 / REFERENCE_VOLUME_MM3) ** (1.0 / 3.0)
    return max(SCALE_STEP, round(round(ratio / SCALE_STEP) * SCALE_STEP, 2))


def brain_scale(atlas: Any) -> float:
    """How many times the adult mouse brain's linear size *atlas*'s brain is (1.0
    for the adult CCFv3 brain).

    Measured once per atlas and kept in the atlas disk cache.
    """
    metadata = getattr(atlas, "metadata", None)
    key = (
        getattr(atlas, "atlas_name", None),
        metadata.get("version") if isinstance(metadata, dict) else None,
        tuple(float(r) for r in atlas.resolution),
        tuple(getattr(atlas, "shape", ()) or ()),
    )
    if key not in _scales:
        measured = cached_volume(
            atlas, "brain_volume_mm3", lambda: np.array([brain_volume_mm3(atlas)])
        )
        _scales[key] = scale_for_volume(float(measured[0]))
    return _scales[key]


__all__ = [
    "REFERENCE_VOLUME_MM3",
    "SAMPLE_UM",
    "SCALE_STEP",
    "annotated_volume_mm3",
    "brain_scale",
    "brain_volume_mm3",
    "scale_for_volume",
]
