"""The pairs of images a fit compares besides its first: the *channels* of
:func:`langslice.register`. Each side takes what that call's *fixed* and *moving* take, one image
a side: a name, an ``Image``, an array (the fixed image grid's for the section, the atlas grid's
for the atlas), a dict of them by section id or a callable ``f(section, plane)``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langslice.core.refusal import RefusalCode, RefusedError

METRICS = ("mutual_information", "local_correlation", "mean_squares")
FORM = (
    "channels is a list of (section_image, atlas_image) or (section_image, atlas_image, "
    "weight) pairs, or dicts with section_image, atlas_image and optional weight, metric and "
    "normalize; each image is a name, an Image, an array, a dict by section id or a callable "
    "f(section, plane)"
)


@dataclass(frozen=True)
class Channel:
    """One pair of images a fit compares besides its first: *section_image* as ``register``'s
    *fixed* takes it, *atlas_image* as its *moving* does."""

    section_image: Any
    atlas_image: Any
    weight: float = 1.0
    metric: str | None = None
    normalize: bool = True

    def payload(self) -> dict[str, Any]:
        """The channel as its record keeps it: an image given by name as its name, any other as
        its type's or its callable's name."""
        return {
            "section_image": named(self.section_image),
            "atlas_image": named(self.atlas_image),
            "weight": self.weight,
            "metric": self.metric,
            "normalize": self.normalize,
        }


def named(value: Any) -> Any:
    """What a record keeps of a slot: a name as it is, else its type or callable's name."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [named(item) for item in value]
    return str(getattr(value, "__name__", type(value).__name__))


def _blank(image: Any) -> bool:
    """Whether *image* is an empty name."""
    return isinstance(image, str) and not image.strip()


def _one(given: Any) -> Channel:
    if isinstance(given, Channel):
        held = given
    elif isinstance(given, Mapping):
        unknown = set(given) - {"section_image", "atlas_image", "weight", "metric", "normalize"}
        if unknown or "section_image" not in given or "atlas_image" not in given:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; got {dict(given)!r}")
        held = Channel(
            given["section_image"],
            given["atlas_image"],
            float(given.get("weight", 1.0)),
            None if given.get("metric") is None else str(given["metric"]),
            bool(given.get("normalize", True)),
        )
    elif isinstance(given, Sequence) and not isinstance(given, str) and len(given) in (2, 3):
        held = Channel(given[0], given[1], float(given[2]) if len(given) == 3 else 1.0)
    else:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; got {given!r}")
    if held.section_image is None or held.atlas_image is None:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; a channel gives both images")
    if _blank(held.section_image) or _blank(held.atlas_image):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; a channel names both images")
    if not math.isfinite(held.weight) or held.weight <= 0.0:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"a channel's weight is above 0; got {held.weight!r}"
        )
    if held.metric is not None and held.metric not in METRICS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"a channel's metric is one of {list(METRICS)} or None; got {held.metric!r}",
        )
    return held


def channels_of(given: Any) -> tuple[Channel, ...]:
    """*given* as channels (``BAD_ARGUMENT``: a bad form, a weight not above 0, a bad metric)."""
    if given is None:
        return ()
    if isinstance(given, (str, Mapping, Channel)) or not isinstance(given, Sequence):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; got {given!r}")
    return tuple(_one(item) for item in given)
