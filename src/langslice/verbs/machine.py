"""The ``machine`` tool: what the machine is doing."""

from __future__ import annotations

from langslice.job.looking.machine import machine_state
from langslice.job.run import Run


def machine(run: Run) -> dict[str, object]:
    """Return what the computer is doing now, from one sample taken when called (about 1 s).
    Writes nothing.

    Each GPU's use and memory, the processors, memory and page file, each drive's free space,
    and the processes using the most of them, each with the LangSlice job it works in (this_job:
    this job's).
    """
    return {"status": "ok", **machine_state(run.job)}
