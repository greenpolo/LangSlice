"""The ``submit`` tool: the run's answer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langslice.job.run import Run, as_list
from langslice.job.submit import submit as submitted


def submit(
    run: Run,
    summary: str,
    notes: Sequence[str],
    interval_breaks: Sequence[str],
) -> dict[str, Any]:
    """End the run. Call once, last.

    Args:
      summary: 1-2 sentences on what you did.
      notes: Short observations to keep.
      interval_breaks: Filenames of sections AFTER a genuine spacing gap (empty if none).
    """
    done = submitted(
        run.job,
        summary=summary,
        notes=as_list(notes),
        interval_breaks=as_list(interval_breaks),
        workspace=run.workspace,
    )
    run.submission.update(
        {
            "summary": done.summary,
            "notes": done.notes,
            "interval_breaks": done.interval_breaks,
        }
    )
    return {"status": "ok", **run.rows()}
