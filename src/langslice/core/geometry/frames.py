"""The coordinate frames a section's points live in, by one name each.

Every argument that says which pixels a point or an image is on takes a
:class:`Frame` (or a raster or picture that carries its own grid), and
``section.map_points(xy, src=..., dst=...)`` is the one route between any two."""

from __future__ import annotations

from enum import StrEnum


class Frame(StrEnum):
    """The coordinate frames of a section's points (module text)."""

    FILE = "file"
    WORKING = "working"
    ORIENTED = "oriented"
    FIT = "fit"
    NATIVE = "native"
    ATLAS_UM = "atlas_um"


ATLAS_FRAMES: frozenset[Frame] = frozenset({Frame.NATIVE, Frame.ATLAS_UM})
