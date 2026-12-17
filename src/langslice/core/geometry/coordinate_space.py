"""The coordinate spaces a section's points live in, by one name each.

Every argument that says which pixels a point or an image is on takes a
:class:`CoordinateSpace` (or a raster or picture that carries its own grid), and
``section.transform_points(xy, src=..., dst=...)`` is the one route between any two.
``fixed`` is the fixed image grid: the section turned and flipped as its orientation
sets it, at the size the fits run at."""

from __future__ import annotations

from enum import StrEnum


class CoordinateSpace(StrEnum):
    """The coordinate spaces of a section's points (module text)."""

    FILE = "file"
    WORKING = "working"
    ORIENTED = "oriented"
    FIXED = "fixed"
    NATIVE = "native"
    ATLAS_UM = "atlas_um"


ATLAS_SPACES: frozenset[CoordinateSpace] = frozenset(
    {CoordinateSpace.NATIVE, CoordinateSpace.ATLAS_UM}
)
