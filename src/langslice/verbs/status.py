"""The ``status`` tool: the status table, the raw channels and what may change."""

from __future__ import annotations

from langslice.core.sections import images as section_images
from langslice.job.looking.status import can_change, raw_channels
from langslice.job.run import Run
from langslice.verbs.descriptions.door_text import untouched


def status(run: Run) -> dict[str, object]:
    """Return stack state (sections, transforms, deformations, damage, images, angles, what the
    run asks you to change). Writes nothing.

    A section's id is its filename, the same in status, look, zoom and job.submit. While nothing is
    placed, the reply says so in one line instead of listing every row.
    """
    job = run.job
    reply: dict[str, object] = {"status": "ok", **run.rows()}
    if untouched(job.state):
        count = len(job.state.slices)
        del reply["rows"]
        reply["note"] = f"{count} sections, none placed yet (all at their starting positions)."
    reply["raw_channels"] = raw_channels(run)
    reply["section_images"] = section_images.summary(job.state)
    reply["can_change"] = can_change(run)
    return reply
