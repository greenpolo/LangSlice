"""A section's landmark pairs: points on the section matched to the atlas."""

from __future__ import annotations

from langslice.core.stack.part import Object, Part, Point, Whole


class Endpoint(Part):
    """Hold one end of a landmark pair as it was placed.

    *canonical_xy* is the point in native atlas-plane pixels for the atlas end,
    fractions of the oriented section for the section end. *picture* is the
    number of the picture it was placed on, *pixel_xy* where on it in picture
    pixels, *registration_context* the placement (atlas plane) that picture was
    drawn under, and *geometry* the panel the point was read on.
    """

    canonical_xy: Point
    picture: Whole
    pixel_xy: Point
    registration_context: Object
    geometry: Object


class Pair(Part):
    """Hold one landmark pair.

    Parameters
    ----------
    id
        The pair's id (``L1``, ``L2``, ...).
    atlas, section
        The endpoints as placed; ``atlas_native_xy`` and ``section_fraction_xy``
        hold them in native atlas-plane pixels and as fractions of the oriented
        section.
    plane
        The atlas plane the pair was placed against (atlas, plane, position,
        angles); the pair is stale while it is not the section's now
        (:func:`langslice.core.geometry.landmarks.stale`).
    """

    id: str
    atlas: Endpoint
    atlas_native_xy: Point
    section: Endpoint
    section_fraction_xy: Point
    plane: Object


class Landmarks(Part):
    """Hold a section's landmark pairs, in the order made, and the number the next pair takes."""

    next_id: Whole = 1
    pairs: tuple[Pair, ...] = ()
