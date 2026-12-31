"""Picture sizes: the long edge of every picture the agent is shown.

The working frame fits are computed on is
:data:`langslice.core.sections.renders.PREVIEW_LONG_EDGE`, never one of these.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Iterator

DEFAULT_EDGE_PX = 1024
OPENING_EDGE_PX = 512
MIN_RESOLUTION = 128
AUTO_RESOLUTION = "auto"
MAX_IMAGES_PER_CALL = 4

_ASKED_EDGE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "langslice_asked_picture_edge", default=None
)


@contextlib.contextmanager
def asked_edge(edge: int | None) -> Iterator[None]:
    """Hold the long edge one call asked for (already clamped) while it draws; None: none."""
    token = _ASKED_EDGE.set(edge)
    try:
        yield
    finally:
        _ASKED_EDGE.reset(token)


def picture_edge(_workspace: object = None, requested: int | None = None) -> int:
    """Long edge of a picture: the one its call asked for, else *requested*, else
    :data:`DEFAULT_EDGE_PX`."""
    return int(_ASKED_EDGE.get() or requested or DEFAULT_EDGE_PX)


def clamp_resolution(value: float | str, max_edge: int) -> tuple[int | None, str]:
    """Hold a requested ``resolution`` (pixels; 0 or empty: default size) between the smallest and
    *max_edge*.

    Returns ``(edge, note)``: the clamped edge (None for the default) and what the reply says when
    it was clamped. Raises :class:`ValueError` when *value* is not a finite number.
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
