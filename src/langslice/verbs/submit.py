"""The ``submit`` tool: the run's answer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langslice.job.run import as_list
from langslice.job.submit import submit

if TYPE_CHECKING:
    from langslice.job.run import Run


def submit_tool(
    run: Run,
    summary: str,
    notes: list[str],
    interval_breaks: list[str],
) -> dict[str, Any]:
    """End the run and answer with ``status`` and every section's row, the cutting angles and the
    interval breaks.
    """
    done = submit(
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
