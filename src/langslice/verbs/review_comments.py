"""The ``review_comments`` tool: the person's review boxes and their comments."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, cast

from langslice.core.jsonable import Json, JsonObject
from langslice.job.looking.review import OPEN, ReviewRow, review_pictures
from langslice.job.run import pictured

if TYPE_CHECKING:
    from PIL import Image

    from langslice.job.run import Run


def review_comments_tool(run: Run) -> dict[str, Json | list[Image.Image]]:
    """Run the ``review_comments`` tool.

    The reply holds ``status``, ``open`` (how many comments are open),
    ``comments`` (each :class:`ReviewRow`'s fields) and the pictures.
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
