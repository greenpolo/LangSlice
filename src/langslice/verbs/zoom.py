"""The ``zoom`` tool: a part of a shown picture, again at a higher resolution."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.looking.look import requested_edge
from langslice.job.looking.zoom import zoom_picture
from langslice.job.run import as_list

if TYPE_CHECKING:
    from langslice.job.run import Run


def zoom_tool(
    run: Run, box: Sequence[float], picture: int, *, region: str = "", resolution: int = 0
) -> dict[str, object]:
    """Draw a box of an earlier picture again; return the ``zoom`` reply.

    The arguments are the declared ones as the model sent them
    (``verbs/descriptions/looking.py``). The reply holds the picture the box
    was read on, whether it was redrawn, the sheet and the box on its tile for
    a box given on a sheet, ``stale`` when the stack changed since, and the new
    picture.
    """
    try:
        number = int(picture or 0) or None
    except (TypeError, ValueError):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "picture is a picture number.") from None
    edge, note = requested_edge(run, resolution)
    done = zoom_picture(
        run.job, run.workspace, as_list(box), picture=number, region=region, size=edge
    )
    reply: dict[str, object] = {
        "status": "ok",
        "picture": done.picture,
        "redrawn": done.redrawn,
    }
    if note:
        reply["resolution_note"] = note
    if done.sheet is not None:
        reply["sheet"] = done.sheet
        reply["box"] = done.box
    if done.stale:
        reply["stale"] = True
    reply["pictures"] = list(done.entries)
    reply[TOOL_MEDIA_PARTS_KEY] = list(done.pictures)
    return reply
