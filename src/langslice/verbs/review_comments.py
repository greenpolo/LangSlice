"""The ``review_comments`` tool: the person's review boxes and their comments."""

from __future__ import annotations

from dataclasses import asdict
from typing import cast

from PIL import Image

from langslice.core.jsonable import Json, JsonObject
from langslice.job.looking.review import OPEN, ReviewRow, review_pictures
from langslice.job.run import Run, pictured


def review_comments(run: Run) -> dict[str, Json | list[Image.Image]]:
    """Read human review comments left in the LangSlice window. Writes nothing.

    Comments stay "open" until the section changes ("revised"). Returns overlays with yellow
    numbered boxes for open comments (plus box_px, look's zoom box on that overlay).

    Returns: ``status``, ``open`` (how many comments are open), ``comments`` (each comment's
      fields) and the pictures.
    """
    reviewed = review_pictures(run.job, run.workspace)
    count = sum(1 for row in reviewed.rows if row.state == OPEN)
    reply: dict[str, Json | list[Image.Image]] = {
        "status": "ok",
        "open": count,
        "comments": [_listed(row) for row in reviewed.rows],
    }
    if not reviewed.rows:
        reply["message"] = "No one has left a review comment on this job."
        return reply
    return pictured(reply, reviewed.looked)


def _listed(row: ReviewRow) -> JsonObject:
    fields = cast("dict[str, Json]", asdict(row))
    return {k: v for k, v in fields.items() if v is not None}
