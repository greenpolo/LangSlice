"""What a picture shows, kept with the picture.

Every picture the core draws comes back with its :class:`PictureNote`: the
sections it shows, its mode, its recipe and caption and, for a placement
picture, the frame and panel it was drawn in (what the job's picture store
computes its saved layers from). A result type that holds a picture
(:class:`~langslice.core.pictures.look.LookPicture`,
:class:`~langslice.core.pictures.zoom.Zoomed`,
:class:`~langslice.core.pictures.placement.Canvas`) gives its note as
``.note``; a picture drawn on its own comes as a :class:`Drawn`. A reply
hands a picture to its door the same way: a :class:`Drawn` among the reply's
media is saved with what it shows (:func:`image_of` gives the image).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from langslice.core.pictures.canvas import PanelFrame
    from langslice.core.pictures.placement import CanvasFrame


@dataclass
class PictureNote:
    """What one picture shows: its sections, its mode and, for a placement
    picture, the frame it was drawn in. ``saved_as`` is the name the picture
    was saved under when it already is one of the job's numbered pictures
    (a door then sends it under that number and does not save it again)."""

    sections: tuple[str, ...] = ()
    mode: str | None = None
    frame: CanvasFrame | None = None
    panel: PanelFrame | None = None
    deformation: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    recipe: dict[str, Any] | None = None
    caption: str | None = None
    saved_as: str | None = None


@dataclass(frozen=True, eq=False)
class Drawn:
    """A picture and what it shows."""

    image: Image.Image
    note: PictureNote


def image_of(item: object) -> Image.Image | None:
    """The image of a reply's media item: a :class:`Drawn`'s, a PIL image
    itself; None for anything else (a text part)."""
    if isinstance(item, Drawn):
        return item.image
    return item if isinstance(item, Image.Image) else None


def drawn_of(item: object) -> Drawn | None:
    """A reply's media item as a :class:`Drawn`: one as it is, a PIL image
    with an empty note (nothing more is known about it); None for anything
    else."""
    if isinstance(item, Drawn):
        return item
    return Drawn(item, PictureNote()) if isinstance(item, Image.Image) else None
