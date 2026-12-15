"""The one picture type: a drawn image and what it shows, saved or not.

Every picture the core draws, a door sends, a script holds or the job folder
keeps is a :class:`Picture`: the image (caption bands burned in), the words of
its caption, the sections and mode it shows, the recipe it can be drawn again
from, the :class:`~langslice.core.pictures.frame.Frame` its content's pixels
are in and its drawn parts (``borders``: the atlas lines' coverage), from
which the job's picture store computes its saved layers. Once saved it has a
``number`` and a ``path``; drawn again, the same type comes back.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw

from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame

VIEW_FILE = "view.json"
GRID_INK = (0, 200, 255)
GRID_LINE_ALPHA = 90
MIN_GRID_STEP = 10


@dataclass(frozen=True, eq=False)
class Picture:
    """One picture.

    ``image`` is the picture with its caption bands, ``caption`` what it says
    in words. ``sections``, ``mode``, ``recipe`` (``{"renderer", "args", ...}``,
    enough to draw it again), ``frame`` (where its content's pixels are),
    ``parts`` (its drawn layers on the frame's grid, ``borders`` the atlas
    lines' coverage), ``deformation`` (the record drawn) and ``um_per_px`` say
    what it shows. ``facts`` is what a
    reply tells of it, ``noted`` what the job's picture index records of it
    besides. ``jpeg``: the exact bytes a door sent, saved as they are.
    ``stale``: drawn from the stack as it was, which has changed since;
    ``redrawn`` False: a zoom cropped from the saved picture. ``number``,
    ``path`` (its ``view.jpg``) and ``saved_as`` (its folder's name) once the
    job saved it: a door then sends it under that number and does not save it
    again.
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
    saved_as: str | None = None
    jpeg: bytes | None = field(default=None, repr=False)

    @classmethod
    def from_jpeg(cls, data: bytes, **shows: Any) -> Picture:
        """The JPEG *data* a door sent, as a picture whose saved file is those bytes."""
        with Image.open(BytesIO(data)) as opened:
            image = opened.convert("RGB")
        return cls(image, jpeg=data, **shows)

    @property
    def placed(self) -> bool:
        """Whether it shows an atlas plane its saved layers are drawn from."""
        return self.frame is not None and self.frame.atlas is not None and "borders" in self.parts

    def unsaved(self, image: Image.Image | None = None) -> Picture:
        """This picture (with *image* in place of its own) as one not saved yet."""
        held = self.image if image is None else image
        jpeg = self.jpeg if image is None else None
        return replace(self, image=held, number=None, path=None, saved_as=None, jpeg=jpeg)

    def atlas_um(self) -> np.ndarray:
        """Every pixel of the saved picture in atlas micrometres, ``(rows,
        cols, 3)`` float32: the atlas axes in the atlas's own order, voxel
        ``i``'s centre at ``i * resolution``; NaN where the picture shows no
        atlas plane (its caption band). ``RefusedError`` ``PRECONDITION`` for a
        picture that is not saved or shows no placement."""
        from langslice.core.pictures.layers import coordinate_map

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
        the section. Not saved yet; its pixels are this one's, so its
        coordinates are too."""
        size = max(MIN_GRID_STEP, int(step))
        image = self.image.convert("RGB").copy()
        draw = ImageDraw.Draw(image, "RGBA")
        width, height = image.size
        for x in range(0, width, size):
            draw.line([(x, 0), (x, height)], fill=(*GRID_INK, GRID_LINE_ALPHA), width=1)
            draw.text((x + 2, 2), str(x), fill=(*GRID_INK, 255))
        for y in range(0, height, size):
            draw.line([(0, y), (width, y)], fill=(*GRID_INK, GRID_LINE_ALPHA), width=1)
            draw.text((2, y + 2), str(y), fill=(*GRID_INK, 255))
        return self.unsaved(image)

    def to_section(self, xy: Any, section: Any, *, grid: str = "fit") -> np.ndarray:
        """Pixels *xy* (``(N, 2)`` ``[x, y]``) of this saved picture as pixels
        of *section* (``grid`` ``fit`` or ``file``), through the atlas point
        under each and the section's registration. NaN for a pixel that shows
        no atlas plane."""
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


def picture_of(item: object) -> Picture | None:
    """A reply's media item as a :class:`Picture`: one as it is, a PIL image
    as a picture nothing more is known about; None for anything else."""
    if isinstance(item, Picture):
        return item
    return Picture(item) if isinstance(item, Image.Image) else None
