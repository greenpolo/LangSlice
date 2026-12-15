"""Picture sizes: the long edge of every picture the agent is shown, per level.

The working frame fits are computed on is
:data:`langslice.core.sections.renders.PREVIEW_LONG_EDGE`, never one of these.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace

PICTURE_EDGES: dict[str, tuple[int, int]] = {
    "low": (256, 512),
    "medium": (384, 768),
    "high": (512, 1024),
    "auto": (512, 1024),
}
AUTO_RESOLUTION = "auto"
MIN_RESOLUTION = 128

MAX_IMAGES_PER_CALL = 4


def resolution_level(ctx: Workspace) -> str:
    """The size level of this run's pictures: a key of :data:`PICTURE_EDGES`,
    the *ctx* settings' level, or ``low`` for one the table lacks."""
    level = ctx.settings.picture_level
    return level if level in PICTURE_EDGES else "low"


def opening_edge(ctx: Workspace) -> int:
    """Long edge of each opening-strip tile at this run's level."""
    return PICTURE_EDGES[resolution_level(ctx)][0]


_ASKED_EDGE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "langslice_asked_picture_edge", default=None
)


@contextlib.contextmanager
def asked_edge(edge: int | None) -> Iterator[None]:
    """Hold the long edge one call asked for while the call draws its pictures.

    Every picture :func:`picture_edge` sizes inside the block takes *edge*
    (already clamped by :func:`clamp_resolution`); None holds nothing.
    """
    token = _ASKED_EDGE.set(edge)
    try:
        yield
    finally:
        _ASKED_EDGE.reset(token)


def picture_edge(ctx: Workspace, requested: int | None = None) -> int:
    """Long edge of each later picture: the one the call asked for
    (:func:`asked_edge`), else the level's, or *requested* at "auto".

    *requested* must already be clamped (:func:`clamp_resolution`); every
    level but "auto" ignores it.
    """
    held = _ASKED_EDGE.get()
    if held:
        return int(held)
    level = resolution_level(ctx)
    if level == AUTO_RESOLUTION and requested:
        return int(requested)
    return PICTURE_EDGES[level][1]


def clamp_resolution(value: float | str, max_edge: int) -> tuple[int | None, str]:
    """Hold a requested ``resolution`` between the smallest and largest edge.

    *value* is the model's ``resolution`` in pixels (0 or empty: the default
    size); *max_edge* is the largest image the driver model takes. Returns
    ``(edge, note)``: the long edge clamped into :data:`MIN_RESOLUTION` ..
    *max_edge* (None for the default size) and what the reply says when it was
    clamped (empty otherwise). Raises :class:`ValueError` when *value* is not
    a finite number.
    """
    if not value:
        return None, ""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("resolution must be a number of pixels")
    low, high = MIN_RESOLUTION, int(max_edge)
    edge = int(round(number))
    if edge < low or edge > high:
        clamped = min(high, max(low, edge))
        note = f"resolution {edge} is outside {low}..{high}; used {clamped}"
        return clamped, note
    return edge, ""
