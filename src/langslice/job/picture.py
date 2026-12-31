"""A picture of the job's: the :class:`Picture`, and the job's saved ones."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from PIL import Image

from langslice.core.pictures.picture import Picture, picture_of
from langslice.core.refusal import RefusedError

if TYPE_CHECKING:
    from langslice.job.job import Job

ARRAY_PERCENTILE = 99.5

Tileable: TypeAlias = "Picture | Image.Image | np.ndarray"


def array_tile(array: np.ndarray) -> Image.Image:
    """An array as a picture to tile: ``uint8`` as it is (gray or RGB), a mask white on black,
    any other numbers stretched from 0 to their :data:`ARRAY_PERCENTILE` percentile above 0."""
    values = np.asarray(array)
    if values.ndim not in (2, 3) or (values.ndim == 3 and values.shape[2] != 3):
        raise RefusedError("an array to tile is (H, W) or (H, W, 3) uint8")
    if values.dtype == np.bool_:
        values = values.astype(np.uint8) * 255
    elif values.dtype != np.uint8:
        numbers = np.nan_to_num(values.astype(np.float32))
        above = numbers[numbers > 0]
        top = float(np.percentile(above, ARRAY_PERCENTILE)) if above.size else 0.0
        values = (
            (np.clip(numbers / top, 0.0, 1.0) * 255.0).astype(np.uint8)
            if top > 0
            else np.zeros(numbers.shape, dtype=np.uint8)
        )
    return Image.fromarray(values).convert("RGB")


def as_picture(item: Tileable) -> Picture:
    """*item* as a :class:`Picture`: a picture as it is, an image or array as a bare picture."""
    return picture_of(item) or Picture(array_tile(np.asarray(item)))


def saved_picture(
    job: Job, number: int, *, image: Image.Image | None = None, caption: str | None = None
) -> Picture:
    """The job's saved picture *number*, its image read from its file unless *image* is given and
    its caption the index's unless *caption* is. Refused for a number the job has not saved."""
    from langslice.job.views import PICTURE_FILE

    record = job.views.lookup(int(number))
    if record is None or not record.path:
        raise RefusedError(f"the job has no saved picture {number}")
    path = job.layout.resolve(record.path) / PICTURE_FILE
    if image is None:
        try:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
        except (OSError, ValueError):
            raise RefusedError(f"picture {number} has no file") from None
    return Picture(
        image,
        caption=(record.caption or "") if caption is None else caption,
        sections=record.sections,
        mode=record.mode,
        number=record.seq,
        path=path,
    )


def reply_pictures(job: Job, entries: Sequence[object], media: Sequence[object]) -> list[Picture]:
    """The pictures a tool's reply carried (*media*), numbered by its ``pictures`` *entries* in
    the same order; one the job did not save has no number or path."""
    listed = [entry for entry in entries if isinstance(entry, dict)]
    images = [held.image for held in map(picture_of, media) if held is not None]
    out: list[Picture] = []
    for place, image in enumerate(images):
        entry: dict[str, object] = listed[place] if place < len(listed) else {}
        number, said = entry.get("id"), entry.get("caption")
        caption = None if said is None else str(said)
        if isinstance(number, int) and job.views.lookup(number) is not None:
            out.append(saved_picture(job, number, image=image, caption=caption))
        else:
            out.append(Picture(image, caption=caption or ""))
    return out


__all__ = ["Picture", "Tileable", "array_tile", "as_picture", "reply_pictures", "saved_picture"]
