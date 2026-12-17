"""The ``status`` tool: the status table, the raw channels and what may change."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langslice.core.sections import images as section_images
from langslice.job.looking.status import can_change, raw_channels
from langslice.verbs.descriptions.door_text import untouched

if TYPE_CHECKING:
    from langslice.job.run import Run


def status_tool(run: Run) -> dict[str, object]:
    """Describe the stack and the run: the status rows (one line while nothing is
    placed), the cutting angles and interval breaks, the raw channels, the section images and what
    the run asks the agent to change.
    """
    job = run.job
    reply: dict[str, object] = {"status": "ok", **run.rows()}
    if untouched(job.state):
        count = len(job.state.slices)
        del reply["rows"]
        reply["note"] = f"{count} sections, none placed yet (all at their starting positions)."
    reply["raw_channels"] = raw_channels(run)
    reply["section_images"] = section_images.summary(job.state, run.workspace.settings)
    reply["can_change"] = can_change(run)
    return reply
