"""The one picture type, and the one JPEG encoding every door sends."""

from __future__ import annotations

import io
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from langslice.core.refusal import RefusedError

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame, Recipe

JPEG_QUALITY = 85
ARRAY_PERCENTILE = 99.5


@dataclass(frozen=True, eq=False)
class Picture:
    """One picture: ``image`` with its caption bands, ``caption`` in words, the ``sections`` and
    ``mode`` it shows, the ``recipe`` it was drawn from, the ``frame`` of its pixels, what of a
    registration it draws ``unwritten``, and ``number`` and ``path`` once the job saved it."""

    image: Image.Image
    caption: str = ""
    sections: tuple[str, ...] = ()
    mode: str | None = None
    recipe: Recipe | None = None
    frame: Frame | None = field(default=None, repr=False)
    unwritten: str = ""
    number: int | None = None
    path: Path | None = None

    def unsaved(self, image: Image.Image | None = None) -> Picture:
        """This picture (with *image* in place of its own) as one not saved yet."""
        return replace(self, image=self.image if image is None else image, number=None, path=None)


def as_picture(item: Picture | Image.Image | np.ndarray) -> Picture:
    """*item* as a :class:`Picture`. An array is ``uint8`` as it is (gray or RGB), a mask white
    on black, other numbers stretched from 0 to their :data:`ARRAY_PERCENTILE` percentile."""
    if isinstance(item, Picture):
        return item
    if isinstance(item, Image.Image):
        return Picture(item)
    values = np.asarray(item)
    if values.ndim not in (2, 3) or (values.ndim == 3 and values.shape[2] != 3):
        raise RefusedError("an array to tile is (H, W) or (H, W, 3) uint8")
    if values.dtype == np.bool_:
        values = values.astype(np.uint8) * 255
    elif values.dtype != np.uint8:
        numbers = np.nan_to_num(values.astype(np.float32))
        above = numbers[numbers > 0]
        top = float(np.percentile(above, ARRAY_PERCENTILE)) if above.size else 0.0
        values = np.zeros(numbers.shape, dtype=np.uint8)
        if top > 0:
            values = (np.clip(numbers / top, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Picture(Image.fromarray(values).convert("RGB"))


def encode_jpeg(img: Image.Image, *, quality: int = JPEG_QUALITY) -> bytes:
    """One image as JPEG bytes (RGB), deterministic: the doors send these and the job saves them."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
