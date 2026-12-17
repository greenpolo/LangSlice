"""The ``status`` tool: the status table, the raw channels and what may change."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from langslice.core.sections import images as section_images
from langslice.job.looking.status import can_change, raw_channels
from langslice.job.project import time_spent
from langslice.verbs.descriptions.door_text import time_span, untouched

if TYPE_CHECKING:
    from langslice.job.run import Run


def status_tool(run: Run) -> dict[str, object]:
    """Describe the stack and the run: the status rows (one line while nothing is
    placed), the cutting angles and interval breaks, the raw channels, the section images, what
    the run asks the agent to change and, when the person set aside a time for the work, the time
    spent against it.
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
    spent = time_spent(job.folder, time.time())
    if spent is not None:
        reply["time"] = (
            f"{time_span(spent.elapsed_minutes)} spent of about {time_span(spent.target_minutes)}"
        )
    return reply
