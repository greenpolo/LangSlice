"""The atlas region under a point of a section's atlas plane, for the
landmark pairs' replies (:mod:`langslice.tools.landmarking.landmarks`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.sampling import ANNOTATION

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace


def plane_annotation(workspace: Workspace, plane: dict[str, Any]) -> np.ndarray:
    """The annotation slice of a section's atlas *plane* (``position_mm``,
    ``plane``, optional ``angles``: ``landmarks.plane_context``), in atlas-native pixels."""

    angles = plane.get("angles") or [0, 0]
    return AtlasPlanes.at(
        workspace.atlas,
        plane["plane"],
        float(plane["position_mm"]),
        float(angles[0]),
        float(angles[1]),
    ).sample(ANNOTATION)


def label_at(annotation: np.ndarray, native_xy: Sequence[float] | np.ndarray) -> int | None:
    """The annotation id at atlas-native point *native_xy*; None off the slice."""
    c, r = int(np.rint(native_xy[0])), int(np.rint(native_xy[1]))
    if 0 <= r < annotation.shape[0] and 0 <= c < annotation.shape[1]:
        return int(annotation[r, c])
    return None


def region_words(structures: dict[int, Any], label: int) -> str:
    """``ACRONYM (name)`` of annotation id *label*."""
    entry = structures.get(label)
    return f"{entry['acronym']} ({entry['name']})" if entry is not None else f"region {label}"
