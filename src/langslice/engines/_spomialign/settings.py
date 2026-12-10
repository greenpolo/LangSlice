"""The numbers the SPOmiAlign tool keeps: its constants, options and the mode of a call."""

from __future__ import annotations

from dataclasses import dataclass

from langslice.engines._shared import blocks
from langslice.engines._shared.devices import AUTO
from langslice.engines._spomialign import engine, matching

CANVAS_EDGE = 1536


FITS = ("transform", "warp", "both")


WRITES = {
    engine.RIGID: ("affine",),
    engine.AFFINE: ("affine",),
    engine.WARP: ("deformation",),
    engine.AFFINE_WARP: ("affine", "deformation"),
}


ENGINE_VERSION = "SPOmiAlign c7f8b7a"


MATCHER = "RoMa roma_outdoor, coarse resolution 560"


MIN_MATCHES = 3


BRIGHTNESS = "8-bit, Nissl rendered dark on white"


NISSL = blocks.NISSL


WORK_W, WORK_H = matching.W, matching.H


@dataclass(frozen=True)
class AtlasWindow:
    """Hold the percentile window the atlas plate is shown through.

    Parameters
    ----------
    low, high
        The percentiles of the atlas image inside the brain that map to
        black ink and to white.
    """

    low: float = 0.5
    high: float = 99.5


ATLAS_WINDOW = AtlasWindow()


def mode_of(fit: str, rigid: bool) -> str:
    """The engine mode of a call's *fit* and *rigid*: ``rigid`` or ``affine``
    for the transform, ``warp``, or ``affine_warp`` for both."""
    if fit == "transform":
        return engine.RIGID if rigid else engine.AFFINE
    return engine.WARP if fit == "warp" else engine.AFFINE_WARP


@dataclass(frozen=True)
class Options:
    """Hold how the engine runs on this machine.

    Parameters
    ----------
    device
        The torch device: ``auto`` (the first GPU when torch sees one, else
        the CPU), ``cpu``, ``cuda`` or a numbered GPU.
    """

    device: str = AUTO
