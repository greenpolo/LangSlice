"""The ``mark_damage`` tool: damage marks written, and their picture."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.pictures.sizes import picture_edge as sized_edge
from langslice.job.changing.damage import mark_damage
from langslice.job.run import as_list

if TYPE_CHECKING:
    from langslice.job.run import Run


def mark_damage_tool(run: Run, section: str, regions: list[str], note: str) -> dict[str, Any]:
    """Run the ``mark_damage`` tool: write, answer, picture.

    Parameters
    ----------
    run
        The run the tool is called in.
    section, regions, note
        The declared arguments as the model sent them
        (``verbs/descriptions/changing.py``).

    Returns
    -------
    dict
        The reply: the section's regions and note after the call, the row
        the write changed, and the picture of the marked regions on the
        section and on the atlas.
    """
    done = mark_damage(
        run.job,
        run.workspace,
        section,
        as_list(regions),
        note,
        picture_edge=sized_edge(run.workspace),
    )

    result: dict[str, Any] = {
        "status": "ok",
        "id": done.id,
        "regions": done.regions,
        "note": done.note,
        "damaged": done.damaged,
        "written": done.written,
    }
    if done.render_failed:
        result["render_failed"] = done.render_failed
    if done.touched:
        result["changed"] = run.changed(done.touched)["changed"]
    if done.pictures:
        caption = (
            f"{done.id}: marked damage regions "
            + ", ".join(done.regions)
            + " shaded on the section under its current registration (left) "
            "and on the atlas (right)"
        )
        result[TOOL_MEDIA_PARTS_KEY] = [
            replace(picture, caption=caption) for picture in done.pictures
        ]
    return result
