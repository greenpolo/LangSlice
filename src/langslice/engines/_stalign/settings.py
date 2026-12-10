"""The numbers the STalign tools keep: constants and options."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from langslice.engines._stalign import engine

Result = TypeVar("Result")


FITS = ("warp", "both")


SORTING_METHODS = ("classic", "em", "none")


ENGINE_VERSION = "STalign 2.0.0 8a84bf1f"


SWAP = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


BRIGHTNESS = "slide 0, tissue 1"


SAME_LEVEL = 1e-6


MIN_SCALE = 1e-12


@dataclass(frozen=True)
class Resolutions:
    """Hold the micrometres the two images are averaged to.

    Parameters
    ----------
    target_um
        The section image's pixel, um.
    source_um
        The atlas image's pixel, um (the published atlas voxel).
    """

    target_um: float = 10.0
    source_um: float = 50.0


@dataclass(frozen=True)
class Pictures:
    """Hold the sizes of the sorting picture.

    Parameters
    ----------
    gap_px
        The white strip between the section and the sorting.
    long_edge
        The longest side of the picture sent.
    """

    gap_px: int = 8
    long_edge: int = 1600


RESOLUTIONS = Resolutions()


PUBLISHED_SORTING: dict[str, Any] = {}


@dataclass(frozen=True)
class Options:
    """Hold how the engine runs on this machine.

    Parameters
    ----------
    device
        ``auto``, ``cpu``, ``cuda`` or a numbered GPU such as ``cuda:1``.
    threads
        The threads STalign may use, and the sections searched at once.
    """

    device: str = "auto"
    threads: int = 4

    @property
    def machine(self) -> engine.Machine:
        """Return where STalign runs."""
        return engine.Machine(self.device, self.threads)
