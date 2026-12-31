"""A section's landmark pairs as the stack stores them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import ConfigDict

from langslice.core.space import Plane
from langslice.core.stack.part import Number, Part, Point, Whole, omitted

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.stack.status import LandmarkCounts


class _Point(Part):
    """An endpoint; its coordinates are finite numbers."""

    model_config = ConfigDict(allow_inf_nan=False)


class PicturePoint(_Point):
    """Pixel *x*, *y* of saved picture *picture*, from its whole image's top-left."""

    picture: Whole
    x: Number
    y: Number


class FilePoint(_Point):
    """A section endpoint in the pixels of the section's image file."""

    file_px: tuple[Number, Number]


class AtlasPoint(_Point):
    """An atlas endpoint in atlas micrometres; *off_plane_um* how far off the section's plane
    it lay when written."""

    atlas_um: tuple[Number, Number, Number]
    off_plane_um: Number | None = omitted()


AtlasEnd = PicturePoint | AtlasPoint
SectionEnd = PicturePoint | FilePoint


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
    """One landmark pair: its endpoints as given, where they land (*atlas_native_xy* in native
    plane pixels, *section_fraction_xy* in fractions of the unrotated file) and its *plane*."""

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
