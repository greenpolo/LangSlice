"""The numbers the STalign tools keep: constants and options."""

from __future__ import annotations

from dataclasses import dataclass

FITS = ("warp", "both")


SORTING_METHODS = ("classic", "em", "none")


ENGINE_VERSION = "LangSlice LDDMM (STalign 2.0 energy and steps)"


@dataclass(frozen=True)
class Options:
    """Where STalign runs on this machine: ``device`` (``auto``, ``cpu``, ``cuda`` or a numbered GPU
    such as ``cuda:1``)."""

    device: str = "auto"
