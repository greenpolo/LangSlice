"""The ``zoom`` tool: a part of a shown picture, again at a higher resolution."""

from __future__ import annotations

from collections.abc import Sequence

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.looking.look import requested_edge
from langslice.job.looking.zoom import zoom_picture
from langslice.job.run import Run, as_list


def zoom(
    run: Run,
    box: Sequence[float] = (),
    picture: int = 0,
    region: str = "",
    resolution: int = 0,
) -> dict[str, object]:
    """Zoom into a pixel box or one atlas region of an earlier picture. Writes nothing.

    Re-reads original file (working copy for positioning) at that picture's saved state (flagged
    stale if stack changed). Dashed green grid prints whole-picture px coordinates, valid in
    further zoom boxes and job.set_landmarks endpoints.

    Args:
      box: [x0, y0, x1, y1] in pixels of the picture as shown (not micrometres), from its
        top-left; the grid numbers on a zoom are in the same pixels. Box or region, not both.
      picture: Picture number (0=newest non-zoom). Box on a sheet zooms that tile's picture.
      region: Atlas acronym/id (descendants included; "X:left"/"X:right" = one hemisphere of
        the animal, on either side of the picture as the placement turns it;
        "X:shown_left"/"X:shown_right" or "X:shown_top"/"X:shown_bottom" = that half as the
        section's picture shows it). Overlay only; draws only its border.
      resolution: Long edge px (0=default).

    Returns: One picture; redrawn=false if cropped from saved image without extra detail.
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
