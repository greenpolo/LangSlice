"""A section's landmark pairs as the stack holds them: the plane each was placed against and
whether it still holds, and the registration a picture of the section is drawn under."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.stack.deformation import LandmarkWarp
from langslice.core.stack.landmarks import Pair
from langslice.core.stack.record_store import linear_key
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack

if TYPE_CHECKING:
    from langslice.core.stack.status import LandmarkCounts


def transform(matrix: Any, points: Any) -> np.ndarray:
    """*points* ``(..., 2)`` through the 2-D affine *matrix* (2x3 or 3x3 on ``[x, y, 1]``)."""
    p = np.asarray(points, dtype=float)
    return (
        np.concatenate([p, np.ones((*p.shape[:-1], 1))], axis=-1)
        @ np.asarray(matrix, dtype=float).T
    )[..., :2]


def plane_context(state: Stack, section: SectionRecord) -> dict[str, Any]:
    """The atlas plane *section* is drawn at, as a pair records it (``Pair.plane``)."""
    return {
        "atlas": state.atlas,
        "plane": state.plane,
        "position_mm": section.position_mm,
        "angles": list(section.angles),
    }


def stale(state: Stack, section: SectionRecord, pair: Pair) -> bool:
    """Whether the atlas plane *pair* (of *section* in *state*) was placed against
    is not the section's now.
    """
    return pair.plane != plane_context(state, section)


def pair_key(pair: Pair) -> str:
    """What of a pair the landmark warp is made from: its two endpoints."""
    from langslice.core.geometry.linear_placement import digest

    return digest({"atlas": pair.atlas_native_xy, "section": pair.section_fraction_xy})


def section_pairs(section: SectionRecord) -> tuple[Pair, ...]:
    """A section's landmark pairs, in the order of its list; none before its first write."""
    return () if section.landmarks is None else section.landmarks.pairs


def landmark_warp(section: SectionRecord) -> LandmarkWarp | None:
    """The pairs and baseline of the landmark warp *section* holds; None when its
    deformation is not a landmark warp.
    """
    if section.deformation is None:
        return None
    return section.deformation.landmark


def landmark_counts(state: Stack, section: SectionRecord) -> LandmarkCounts | None:
    """``{"total", "stale"}`` of the section's pairs (``stale``: placed against another atlas
    plane than the section's now); None when it has none."""
    pairs = section_pairs(section)
    if not pairs:
        return None
    return {"total": len(pairs), "stale": sum(stale(state, section, pair) for pair in pairs)}


def context(state: Stack, section: SectionRecord) -> dict[str, Any]:
    """The registration a picture of *section* is drawn under (its ``registration_context``):
    the atlas plane, the linear placement's key, the orientation and the deformation's key."""
    return {
        "plane": plane_context(state, section),
        "linear_key": linear_key(state, section),
        "orientation": {"rotate_quarter": section.rotation_deg, "flip": section.flip},
        "deformation_key": section.deformation_key,
    }
