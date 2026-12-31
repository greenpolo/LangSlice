"""The one picture type, its recipe, and the one JPEG encoding every door sends."""

from __future__ import annotations

import io
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from pydantic import JsonValue

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame, Recipe

JPEG_QUALITY = 85
TOOL_MEDIA_PARTS_KEY = "images"
"""The key a tool reply's pictures travel under."""


@dataclass(frozen=True, eq=False)
class Picture:
    """One picture: ``image`` with its caption bands and ``caption`` in words; what it shows
    (``sections``, ``mode``, ``recipe``, ``frame`` where its content's pixels are, ``parts``
    its drawn layers); ``noted`` what the saved index records besides; ``number`` and ``path``
    (its ``view.jpg``) once the job saved it."""

    image: Image.Image
    caption: str = ""
    sections: tuple[str, ...] = ()
    mode: str | None = None
    recipe: Recipe | None = None
    frame: Frame | None = field(default=None, repr=False)
    parts: dict[str, np.ndarray] = field(default_factory=dict[str, np.ndarray], repr=False)
    noted: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue], repr=False)
    number: int | None = None
    path: Path | None = None

    def unsaved(self, image: Image.Image | None = None) -> Picture:
        """This picture (with *image* in place of its own) as one not saved yet."""
        return replace(self, image=self.image if image is None else image, number=None, path=None)


def picture_of(item: object) -> Picture | None:
    """A reply's media item as a :class:`Picture`, or None for anything else."""
    if isinstance(item, Picture):
        return item
    return Picture(item) if isinstance(item, Image.Image) else None


def encode_jpeg(img: Image.Image, *, quality: int = JPEG_QUALITY) -> bytes:
    """One image as JPEG bytes (RGB), deterministic: the doors send these and the job saves them."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
