"""A picture of the job's: the :class:`Picture`.

One type for every picture a script or a plugin tool holds: one a section or
a proposal drew, a sheet, a captioned picture, one a tool's reply carried and
one saved in the job folder. It keeps what it shows with the image, so
whoever saves it (a tool's door with its reply, ``job.pictures.show`` at
once) saves the same thing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.pictures.drawn import Drawn, PictureNote, image_of
from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.job.job import Job

ARRAY_PERCENTILE = 99.5


@dataclass(frozen=True, eq=False)
class Picture:
    """One picture: the image and, once it is saved, where.

    Attributes
    ----------
    image
        The picture (PIL), with its caption bands drawn in.
    caption
        What its caption says, in words; empty for a picture with none.
    number
        Its picture number among the job's saved pictures, what ``zoom``'s
        ``picture`` takes; None until it is saved.
    path
        Its saved ``view.jpg`` (absolute); the folder beside it holds the
        picture's ``view.json`` and, for a placement picture, its atlas
        layers (``labels.tif``, ``borders.png``). None until it is saved.
    shows
        What the picture store records it as showing (its sections, its mode,
        a placement picture's frame): LangSlice's own bookkeeping, which
        travels with the picture so that whoever saves it saves the same.

    A picture a section, a proposal or ``job.pictures`` drew is not saved:
    a tool returns it in its ``ToolResult`` and it is saved and numbered with
    the reply; ``job.pictures.show`` saves one at once. The pictures of a
    tool's reply (``reply.pictures``) are saved ones.
    """

    image: Image.Image
    caption: str = ""
    number: int | None = None
    path: Path | None = None
    shows: PictureNote | None = field(default=None, repr=False)

    def atlas_um(self) -> np.ndarray:
        """Every pixel of the saved picture in atlas micrometres, ``(rows,
        cols, 3)`` float32: the three channels are the atlas axes in the
        atlas's own order, voxel ``i``'s centre at ``i * resolution``; NaN
        where the picture shows no atlas plane (its caption band).
        ``RefusedError`` ``PRECONDITION`` for a picture that is not saved or
        shows no placement."""
        from langslice.core.pictures.layers import coordinate_map
        from langslice.job.pictures import VIEW_FILE

        if self.path is None:
            raise RefusedError(
                RefusalCode.PRECONDITION,
                "the picture is not saved yet: save it with job.pictures.show first",
            )
        try:
            return coordinate_map(self.path.parent / VIEW_FILE)
        except (ValueError, OSError) as exc:
            raise RefusedError(RefusalCode.PRECONDITION, str(exc)) from exc

    def gridded(self, step: int = 100) -> Picture:
        """The picture with a light grid every *step* of its pixels, each line
        labelled with its pixel coordinate: read a point's ``[x, y]`` off it,
        then :meth:`to_section` of the saved gridded picture carries it onto
        the section. A new picture, not saved yet (``job.pictures.show``
        saves it under a number of its own, whose file has the grid); its
        pixels are this one's, so its coordinates are too."""
        from PIL import ImageDraw

        size = max(10, int(step))
        image = self.image.convert("RGB").copy()
        draw = ImageDraw.Draw(image, "RGBA")
        width, height = image.size
        for x in range(0, width, size):
            draw.line([(x, 0), (x, height)], fill=(0, 200, 255, 90), width=1)
            draw.text((x + 2, 2), str(x), fill=(0, 200, 255, 255))
        for y in range(0, height, size):
            draw.line([(0, y), (width, y)], fill=(0, 200, 255, 90), width=1)
            draw.text((2, y + 2), str(y), fill=(0, 200, 255, 255))
        note = None if self.shows is None else replace(self.shows, saved_as=None)
        return Picture(image=image, caption=self.caption, shows=note)

    def to_section(self, xy: Any, section: Any, *, grid: str = "fit") -> np.ndarray:
        """Pixels *xy* (``(N, 2)`` ``[x, y]``) of this saved picture as pixels
        of *section* (``grid`` ``fit`` or ``file``), through the atlas point
        under each and the section's registration: where on the section a
        point you read off the picture lies. NaN for a pixel that shows no
        atlas plane."""
        held = self.atlas_um()
        points = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        rows = np.clip(np.round(points[:, 1]).astype(int), 0, held.shape[0] - 1)
        cols = np.clip(np.round(points[:, 0]).astype(int), 0, held.shape[1] - 1)
        under = held[rows, cols].astype(np.float64)
        found = np.full((len(points), 2), np.nan)
        known = np.isfinite(under).all(axis=1)
        if known.any():
            found[known] = section.from_atlas_um(under[known], grid=grid)
        return found


def drawn(image: Image.Image, held: PictureNote | None) -> Picture:
    """*image* as a picture not saved yet, with what it shows."""
    caption = "" if held is None or held.caption is None else str(held.caption)
    return Picture(image=image, caption=caption, shows=held)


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
    if isinstance(item, Picture):
        return item
    image = item if isinstance(item, Image.Image) else array_tile(np.asarray(item))
    return Picture(image=image)


def handed_over(item: Any) -> Drawn:
    """*item* (a picture, a PIL image or an array) for the door that sends
    it: its image with what it shows and, for a saved one, the number it
    already has (``saved_as``)."""
    picture = as_picture(item)
    return Drawn(picture.image, picture.shows or PictureNote())


def saved(picture: Picture, name: str, folder: Path, caption: str | None) -> Picture:
    """*picture* once the store saved it as *name* in *folder*."""
    from langslice.job.pictures import PICTURE_FILE, view_number

    held = replace(picture.shows or PictureNote(), saved_as=name)
    return Picture(
        image=picture.image,
        caption=picture.caption if caption is None else str(caption),
        number=view_number(name),
        path=folder / PICTURE_FILE,
        shows=held,
    )


def saved_picture(
    job: Job, number: int, *, image: Image.Image | None = None, caption: str | None = None
) -> Picture:
    """The job's saved picture *number* as a :class:`Picture`: its file read
    unless the *image* is at hand, with the caption the index holds unless
    one is given. ``RefusedError`` ``NOT_FOUND`` for a number the job has no
    picture of."""
    from langslice.job.pictures import PICTURE_FILE

    record = job.views.lookup(int(number))
    if record is None or not record.path:
        raise RefusedError(RefusalCode.NOT_FOUND, f"the job has no saved picture {number}")
    path = Path(job.layout.resolve(record.path)) / PICTURE_FILE
    if image is None:
        job.views.flush()
        try:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
        except OSError as exc:
            raise RefusedError(
                RefusalCode.NOT_FOUND, f"picture {number} has no file: {exc}"
            ) from exc
    said = record.caption if caption is None else caption
    return Picture(
        image=image,
        caption=str(said or ""),
        number=int(record.seq),
        path=path,
        shows=PictureNote(sections=tuple(record.sections), mode=record.mode, saved_as=record.name),
    )


def reply_pictures(job: Job, entries: Sequence[object], media: Sequence[object]) -> list[Picture]:
    """The pictures of a tool's reply as :class:`Picture` objects: *media*
    are the pictures the reply carried (PIL images or
    :class:`~langslice.core.pictures.drawn.Drawn`), *entries* its
    ``pictures`` list, which numbers them in the same order. A picture the
    job did not save (a dry run) has no number or path."""
    listed = [entry for entry in entries if isinstance(entry, dict)]
    images = [image for image in map(image_of, media) if image is not None]
    out: list[Picture] = []
    for place, image in enumerate(images):
        entry: dict[str, Any] = listed[place] if place < len(listed) else {}
        number, caption = entry.get("id"), entry.get("caption")
        if isinstance(number, int) and job.views.lookup(number) is not None:
            out.append(saved_picture(job, number, image=image, caption=caption))
        else:
            out.append(Picture(image=image, caption=str(caption or "")))
    return out
