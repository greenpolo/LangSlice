"""The ``review_comments`` tool: what a person marked in the LangSlice window, drawn as
numbered boxes on each section's overlay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from PIL import Image, ImageDraw

from langslice.core.pictures import look as looks
from langslice.core.pictures.captions import font
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import OverlayRequest
from langslice.job.looking.look import NotShown, not_shown, split_shown
from langslice.job.review import Comment, read_comments, revised

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

REVIEW_TOOL = "review_comments"
BOX_COLOUR = (255, 214, 10)
LABEL_COLOUR = (0, 0, 0)


@dataclass(frozen=True)
class ReviewRow:
    """One comment as the tool answers it; ``picture`` and ``box_px`` where it is drawn."""

    id: str
    section: str
    comment: str
    box: list[float]
    state: Literal["open", "revised"]
    picture: int | None = None
    box_px: list[int] | None = None


@dataclass(frozen=True)
class Reviewed:
    """Every comment, and the pictures of the open ones saved and left out."""

    rows: list[ReviewRow] = field(default_factory=list[ReviewRow])
    pictures: list[Picture] = field(default_factory=list[Picture])
    not_shown: list[NotShown] = field(default_factory=list[NotShown])


def _outline(
    image: Image.Image, content: tuple[int, int], label: str, box: list[float]
) -> list[int]:
    """Outline *box* (fractions of the *content*) on *image* in place, labelled; its pixels."""
    width, height = content
    draw = ImageDraw.Draw(image)
    face = font(max(12, min(22, round(min(width, height) / 35))))
    x0, y0, x1, y1 = box
    corners = [
        round(x0 * (width - 1)),
        round(y0 * (height - 1)),
        round(x1 * (width - 1)),
        round(y1 * (height - 1)),
    ]
    draw.rectangle(corners, outline=BOX_COLOUR, width=max(2, round(min(width, height) / 250)))
    left, top, right, bottom = draw.textbbox((0, 0), label, font=face)
    w, h = right - left + 8, bottom - top + 6
    x = min(max(corners[0], 0), width - w)
    y = corners[1] - h if corners[1] - h >= 0 else corners[1]
    draw.rectangle((x, y, x + w - 1, y + h - 1), fill=BOX_COLOUR)
    draw.text((x + 4 - left, y + 3 - top), label, fill=LABEL_COLOUR, font=face)
    return corners


def review_pictures(job: Job, workspace: Workspace) -> Reviewed:
    """Every review comment with its state (``open``: the section is as it was when the person
    commented; ``revised``: changed since) and, per section with open comments, its ``look``
    overlay with the boxes numbered by comment; at most ``Job.picture_cap`` shown."""
    state = job.state
    comments = read_comments(job.layout)
    marked: dict[str, list[Comment]] = {}
    for comment in comments:
        if not revised(comment, state):
            marked.setdefault(comment.section, []).append(comment)
    drawn: list[tuple[Picture, dict[str, list[int]]]] = []
    for section, held in marked.items():
        picture = looks.look(
            workspace, state, OverlayRequest(section=section), store=job.deformations
        )
        content = picture.image.size if picture.frame is None else picture.frame.size
        boxes = {c.id: _outline(picture.image, content, f"#{c.id}", c.box) for c in held}
        drawn.append((picture, boxes))
    kept, rest = split_shown(job, drawn)
    saved = job.views.write(tool=REVIEW_TOOL, pictures=[p for p, _boxes in kept], arguments={})
    where = {
        comment: (picture.number, pixels)
        for picture, (_drawn, boxes) in zip(saved, kept, strict=True)
        for comment, pixels in boxes.items()
    }
    rows = [
        ReviewRow(
            c.id,
            c.section,
            c.text,
            c.box,
            "open" if c.section in marked else "revised",
            *where.get(c.id, (None, None)),
        )
        for c in comments
    ]
    return Reviewed(rows, saved, not_shown([p for p, _boxes in rest], "overlay"))
