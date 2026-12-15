"""The ``machine`` tool: what the computer is doing now and over the last minutes."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from langslice.runtime.monitor import machine_now

if TYPE_CHECKING:
    from langslice.job.job import Job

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
