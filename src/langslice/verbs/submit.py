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
    *,
    tool_context: Any = None,
) -> dict[str, Any]:
    """Run the ``submit`` tool: end the run and answer with the whole table.

    Parameters
    ----------
    run
        The run the tool is called in.
    summary, notes, interval_breaks, tool_context
        The declared arguments as the model sent them
        (``verbs/descriptions/bookkeeping.py``).

    Returns
    -------
    dict
        ``status`` and every section's row, the cutting angles and the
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
    if tool_context is not None:
        tool_context.actions.escalate = True
    return {"status": "ok", **run.rows()}
