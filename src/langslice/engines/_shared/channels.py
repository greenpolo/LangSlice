"""The pairs of images a fit compares besides its first: the *channels* of
:func:`langslice.engines.fireants`, ``fireants_affine``, ``elastix``,
``elastix_warp`` and ``custom``.

A channel pairs one of the section's images (a raw channel, ``preprocessed``
or one a script made with ``c.writes.add_image``) with one of the atlas's (its
own or one added with ``job.atlas.add_image``); both are placed on the fit's
grid as its first pair is, with its masks, and the engine adds a loss term
for the pair, weighted *weight* and compared by *metric* (None: the fit's
own). With *normalize* (the default) each image is stretched as the first
pair's are (the section's 1st to 99th percentile in the footprint, the atlas
image's range in the brain, to 0 to 1); without it each keeps its own values
(the section image's 0 to 255 read as 0 to 1, the atlas image as painted), as
a mask or a painted map needs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langslice.core.atlas.images import resolve_image
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.tools.changing.images import check_image

if TYPE_CHECKING:
    from PIL import Image

    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

METRICS = ("mutual_information", "local_correlation", "mean_squares")
FORM = (
    "channels is a list of (section_image, atlas_image) or (section_image, atlas_image, "
    "weight) pairs, or dicts with section_image, atlas_image and optional weight, metric and "
    "normalize"
)


@dataclass(frozen=True)
class Channel:
    """One pair of images a fit compares besides its first."""

    section_image: str
    atlas_image: str
    weight: float = 1.0
    metric: str | None = None
    normalize: bool = True

    def payload(self) -> dict[str, Any]:
        return {
            "section_image": self.section_image,
            "atlas_image": self.atlas_image,
            "weight": self.weight,
            "metric": self.metric,
            "normalize": self.normalize,
        }


def _one(given: Any) -> Channel:
    if isinstance(given, Channel):
        held = given
    elif isinstance(given, Mapping):
        unknown = set(given) - {"section_image", "atlas_image", "weight", "metric", "normalize"}
        if unknown or "section_image" not in given or "atlas_image" not in given:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; got {dict(given)!r}")
        held = Channel(
            str(given["section_image"]),
            str(given["atlas_image"]),
            float(given.get("weight", 1.0)),
            None if given.get("metric") is None else str(given["metric"]),
            bool(given.get("normalize", True)),
        )
    elif isinstance(given, Sequence) and not isinstance(given, str) and len(given) in (2, 3):
        held = Channel(str(given[0]), str(given[1]), float(given[2]) if len(given) == 3 else 1.0)
    else:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; got {given!r}")
    if not held.section_image.strip() or not held.atlas_image.strip():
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
    """*given* as channels: None or empty for none, a list of pairs,
    triples, dicts or :class:`Channel`. ``BAD_ARGUMENT`` for another form, a
    weight that is not above 0 or an unknown metric."""
    if given is None:
        return ()
    if isinstance(given, (str, Mapping, Channel)) or not isinstance(given, Sequence):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{FORM}; got {given!r}")
    return tuple(_one(item) for item in given)


def checked(
    job: Job, workspace: Workspace, records: Sequence[Section], channels: Sequence[Channel]
) -> tuple[Channel, ...]:
    """*channels* once every one of *records* has each section image
    (``NOT_FOUND`` otherwise) and the atlas has each atlas image
    (``BAD_ARGUMENT`` otherwise)."""
    held = []
    for channel in channels:
        name = check_image(job, workspace, records, channel.section_image)
        try:
            resolve_image(workspace.atlas, channel.atlas_image)
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        held.append(
            Channel(name, channel.atlas_image, channel.weight, channel.metric, channel.normalize)
        )
    return tuple(held)


def on_grid(
    workspace: Workspace, state: Stack, grid: Any, channels: Sequence[Channel]
) -> list[tuple[Channel, Image.Image]]:
    """Each channel with its section image on the fit grid *grid*."""
    from langslice.core.fits import deformation

    return [
        (channel, deformation.section_image(workspace, state, grid, channel.section_image)[0])
        for channel in channels
    ]
