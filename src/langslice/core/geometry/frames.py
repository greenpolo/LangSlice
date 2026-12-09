"""The coordinate frames a section's points live in, by one name each.

Every argument that says which pixels a point or an image is on takes a
:class:`Frame` (or a raster or picture that carries its own grid), and
``section.map_points(xy, src=..., dst=...)`` is the one route between any two.

* ``file``: pixel centres of the image file as stored, unoriented.
* ``working``: the working copy LangSlice reads the file through, unoriented.
* ``oriented``: the working copy with the section's quarter turn and flip.
* ``fit``: the oriented fit grid every fit and every written transform uses.
* ``native``: pixels of the section's native atlas plane.
* ``atlas_um``: atlas micrometres, the atlas's axis order.
"""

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
