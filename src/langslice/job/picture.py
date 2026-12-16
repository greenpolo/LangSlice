"""A picture of the job's: the :class:`Picture`, and the job's saved ones."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.pictures.picture import Picture, picture_of
from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.job.job import Job
    from langslice.job.views import PictureRecord

ARRAY_PERCENTILE = 99.5


def array_tile(array: np.ndarray) -> Image.Image:
    """An array as a picture to tile: ``uint8`` as it is (gray or RGB), a
    mask white on black, any other numbers stretched from 0 to their
    :data:`ARRAY_PERCENTILE` percentile above zero."""
    values = np.asarray(array)
    if values.ndim not in (2, 3) or (values.ndim == 3 and values.shape[2] != 3):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, "an array to tile is (H, W) or (H, W, 3) uint8"
        )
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


def as_picture(item: Any) -> Picture:
    """*item* as a :class:`Picture`: one as it is, a PIL image or an array
    (:func:`array_tile`) as a picture nothing more is known about."""
    return picture_of(item) or Picture(array_tile(np.asarray(item)))


def saved(picture: Picture, name: str, folder: Path, caption: str | None) -> Picture:
    """*picture* once the store saved it as *name* in *folder*."""
    from langslice.job.views import PICTURE_FILE, view_number

    return replace(
        picture,
        caption=picture.caption if caption is None else str(caption),
        number=view_number(name),
        path=folder / PICTURE_FILE,
        saved_as=name,
    )


def saved_image(job: Job, record: PictureRecord) -> Image.Image | None:
    """A saved picture's image: from memory (a dry run's newest), else its file; None when
    neither holds it."""
    from langslice.job.views import PICTURE_FILE

    try:
        if record.picture is not None:
            return record.picture.image.convert("RGB")
        if record.path:
            path = Path(job.layout.resolve(record.path)) / PICTURE_FILE
            if path.is_file():
                with Image.open(path) as opened:
                    return opened.convert("RGB")
    except (OSError, ValueError):
        return None
    return None


def saved_picture(
    job: Job, number: int, *, image: Image.Image | None = None, caption: str | None = None
) -> Picture:
    """The job's saved picture *number*: its image read (:func:`saved_image`) unless the *image*
    is at hand, with the caption the index holds unless one is given.
    ``RefusedError`` ``NOT_FOUND`` for a number the job has no picture of."""
    from langslice.job.views import PICTURE_FILE

    record = job.views.lookup(int(number))
    if record is None or not record.path:
        raise RefusedError(RefusalCode.NOT_FOUND, f"the job has no saved picture {number}")
    if image is None:
        job.views.flush()
        image = saved_image(job, record)
        if image is None:
            raise RefusedError(RefusalCode.NOT_FOUND, f"picture {number} has no file")
    said = record.caption if caption is None else caption
    return Picture(
        image,
        caption=str(said or ""),
        sections=tuple(record.sections),
        mode=record.mode,
        number=int(record.seq),
        path=Path(job.layout.resolve(record.path)) / PICTURE_FILE,
        saved_as=record.name,
    )


def reply_pictures(job: Job, entries: Sequence[object], media: Sequence[object]) -> list[Picture]:
    """The pictures of a tool's reply: *media* are the pictures it carried,
    *entries* its ``pictures`` list, which numbers them in the same order. A
    picture the job did not save (a dry run) has no number or path."""
    listed = [entry for entry in entries if isinstance(entry, dict)]
    images = [held.image for held in map(picture_of, media) if held is not None]
    out: list[Picture] = []
    for place, image in enumerate(images):
        entry: dict[str, Any] = listed[place] if place < len(listed) else {}
        number, caption = entry.get("id"), entry.get("caption")
        if isinstance(number, int) and job.views.lookup(number) is not None:
            out.append(saved_picture(job, number, image=image, caption=caption))
        else:
            out.append(Picture(image, caption=str(caption or "")))
    return out


__all__ = [
    "Picture",
    "array_tile",
    "as_picture",
    "reply_pictures",
    "saved",
    "saved_image",
    "saved_picture",
]
