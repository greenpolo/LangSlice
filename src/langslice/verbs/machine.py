"""The ``machine`` tool: what the machine is doing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langslice.job.looking.machine import machine_state

if TYPE_CHECKING:
    from langslice.job.run import Run


def machine_tool(run: Run) -> dict[str, object]:
    """Run the ``machine`` tool: ``status`` and :func:`machine_state`."""
    return {"status": "ok", **machine_state(run.job)}
