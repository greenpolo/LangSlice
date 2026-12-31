"""The ``mark_damage`` tool: damage marks written, and their picture."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.pictures.sizes import picture_edge as sized_edge
from langslice.job.changing.damage import mark_damage as marked
from langslice.job.run import Run, as_list


def mark_damage(
    run: Run, section: str, regions: Sequence[str], note: str = "", resolution: int = 0
) -> dict[str, Any]:
    """Mark atlas regions missing or folded over other tissue. Every fit leaves marked regions
    out (deepslice leaves the section out of its vote); register takes damage=False to compare
    them. A fit of your own takes the same marks as AtlasMask.damage(section).on(section,
    planes), on any plane.

    Marks move with registration and take effect on the next fit (leaving current transform and
    deformation unchanged). Mark only large missing or folded regions (never fitted); not small
    tears, holes, low contrast, or intact shifted tissue (use landmarks for displaced pieces).
    One write.

    Args:
      section: Filename.
      regions: Acronyms/names/ids (descendants included; "X:left"/"X:right" = one hemisphere of
        the animal, on either side of the picture as the placement turns it;
        "X:shown_left"/"X:shown_right" or "X:shown_top"/"X:shown_bottom" = that half as the
        section's picture shows it). Replaces marks; empty clears.
      note: Damage note (user note stays first).
      resolution: Long edge px (0=default).

    Returns: Side-by-side shaded section and atlas preview.
    """
    done = marked(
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
