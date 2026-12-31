"""The one picture type: a drawn image and what it shows, saved or not."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame


@dataclass(frozen=True, eq=False)
class Picture:
    """One picture.

    ``image`` is the picture with its caption bands, ``caption`` what it says in words.
    ``sections``, ``mode``, ``recipe`` (what drew it, and its ``frames``), ``frame`` (where its
    content's pixels are), ``parts`` (its drawn layers on the frame's grid), ``deformation`` and
    ``um_per_px`` say what it shows. ``facts`` is what a reply tells of it, ``noted`` what the
    job's picture index records besides. ``stale``: drawn from the stack as it was, which has
    changed since; ``redrawn`` False: a zoom cropped from the saved picture. ``number`` and
    ``path`` (its ``view.jpg``) are set once the job saved it: a door then sends it under that
    number and does not save it again.
    """

    image: Image.Image
    caption: str = ""
    sections: tuple[str, ...] = ()
    mode: str | None = None
    recipe: dict[str, Any] | None = None
    frame: Frame | None = field(default=None, repr=False)
    parts: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    deformation: str | None = None
    um_per_px: float = 0.0
    facts: dict[str, Any] = field(default_factory=dict, repr=False)
    noted: dict[str, Any] = field(default_factory=dict, repr=False)
    stale: bool = False
    redrawn: bool = True
    number: int | None = None
    path: Path | None = None

    @property
    def placed(self) -> bool:
        """Whether it shows an atlas plane."""
        return self.frame is not None and self.frame.atlas is not None

    def unsaved(self, image: Image.Image | None = None) -> Picture:
        """This picture (with *image* in place of its own) as one not saved yet."""
        return replace(self, image=self.image if image is None else image, number=None, path=None)


def picture_of(item: object) -> Picture | None:
    """A reply's media item as a :class:`Picture`, or None for anything else."""
    if isinstance(item, Picture):
        return item
    return Picture(item) if isinstance(item, Image.Image) else None
