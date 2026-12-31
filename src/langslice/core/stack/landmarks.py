"""A section's landmark pairs as the stack stores them."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated

from pydantic import AfterValidator, Discriminator, Tag

from langslice.core.space import Plane
from langslice.core.stack.part import Number, Part, Point, Whole, omitted

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.stack.status import LandmarkCounts


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("a coordinate is a finite number")
    return value


Finite = Annotated[Number, AfterValidator(_finite)]


class PicturePoint(Part):
    """Pixel *x*, *y* of saved picture *picture*, from its whole image's top-left."""

    picture: Whole
    x: Finite
    y: Finite


class FilePoint(Part):
    """A section endpoint in the pixels of the section's image file."""

    file_px: tuple[Finite, Finite]


class AtlasPoint(Part):
    """An atlas endpoint in atlas micrometres (the atlas's axis order); *off_plane_um* is how
    far it lay off the section's plane when it was written."""

    atlas_um: tuple[Finite, Finite, Finite]
    off_plane_um: Number | None = omitted()


def _kind(value: object) -> str | None:
    """The key that names an endpoint's kind: ``picture``, ``file_px`` or ``atlas_um``."""
    keys = type(value).model_fields if isinstance(value, Part) else value
    if not isinstance(keys, Mapping):
        return None
    return next((key for key in ("picture", "file_px", "atlas_um") if key in keys), None)


AtlasEnd = Annotated[
    Annotated[PicturePoint, Tag("picture")] | Annotated[AtlasPoint, Tag("atlas_um")],
    Discriminator(_kind),
]
SectionEnd = Annotated[
    Annotated[PicturePoint, Tag("picture")] | Annotated[FilePoint, Tag("file_px")],
    Discriminator(_kind),
]


class PairPlane(Part):
    """The atlas plane a pair's atlas endpoint was placed on."""

    atlas: str
    plane: Plane
    position_mm: Number
    angles: tuple[Number, Number]

    @classmethod
    def of(cls, state: Stack, section: SectionRecord) -> PairPlane:
        """*section*'s atlas plane now."""
        return cls(
            atlas=state.atlas,
            plane=state.plane,
            position_mm=section.position_mm,
            angles=section.angles,
        )


class Pair(Part):
    """One landmark pair: its endpoints as given, where they land (*atlas_native_xy* in the
    plane's native pixels, *section_fraction_xy* in fractions of the unrotated image file)
    and the *plane* it was placed against."""

    id: str
    atlas: AtlasEnd
    atlas_native_xy: Point
    section: SectionEnd
    section_fraction_xy: Point
    plane: PairPlane


class Landmarks(Part):
    """A section's landmark pairs, in list order, and the number the next pair takes."""

    next_id: Whole = 1
    pairs: tuple[Pair, ...] = ()


def stale(state: Stack, section: SectionRecord, pair: Pair) -> bool:
    """Whether *pair* was placed against another atlas plane than *section*'s now."""
    return pair.plane != PairPlane.of(state, section)


def landmark_counts(state: Stack, section: SectionRecord) -> LandmarkCounts | None:
    """``{"total", "stale"}`` of the section's pairs; None when it has none."""
    pairs = section.pairs
    if not pairs:
        return None
    return {"total": len(pairs), "stale": sum(stale(state, section, pair) for pair in pairs)}
