"""The ``machine`` tool: what the computer is doing now and over the last minutes.

Several agents share one computer; a fit that crawls may be waiting on
another's. :func:`machine_state` answers the machine monitor's newest sample
(:func:`langslice.runtime.monitor.machine_now`: the GPU's use and memory and
who holds it, the processors, memory, disks and the processes using the most,
each with its job) and a minute-by-minute history, so an agent asks once
instead of polling. Writes nothing.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from langslice.runtime.monitor import machine_now

if TYPE_CHECKING:
    from langslice.job.job import Job
    from langslice.tools.run import Run

HISTORY_MINUTES = 15.0


def machine_state(job: Job) -> dict[str, Any]:
    """The machine now and per minute of the last :data:`HISTORY_MINUTES`,
    with ``this_job`` the processes working in *job*'s folder."""
    found = machine_now(HISTORY_MINUTES)
    here = _same(str(job.layout.folder))
    now = found.get("now")
    if isinstance(now, dict):
        found["this_job"] = [
            process["pid"]
            for process in now.get("processes", [])
            if process.get("job") and _same(str(process["job"])) == here
        ]
    return found


def _same(path: str) -> str:
    """*path* as one spelling of the folder it names."""
    return os.path.normcase(os.path.realpath(path))


def machine_tool(run: Run) -> dict[str, object]:
    """Run the ``machine`` tool: ``status`` and :func:`machine_state`."""
    return {"status": "ok", **machine_state(run.job)}
