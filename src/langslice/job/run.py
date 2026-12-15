"""What every tool body of one run shares: the job, the workspace, the run's settings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import compact_rows
from langslice.core.workspace import Workspace
from langslice.job.job import Job
from langslice.job.looking.status import stack_status
from langslice.job.settings.spec import JobSpec

if TYPE_CHECKING:
    from langslice.job.looking.look import Looked


@dataclass
class Run:
    """One run, as every tool body sees it."""

    job: Job
    workspace: Workspace
    spec: JobSpec
    max_view_edge: int
    submission: dict[str, Any]
    level: str

    @property
    def state(self) -> Stack:
        return self.job.state

    def shows(self, view: bool) -> bool:
        """Whether a change tool answers with its picture: *view*, or True when forced."""
        return bool(view) or bool(self.spec.force_view)

    def rows(self) -> dict[str, Any]:
        """The whole status table, the cutting angles and the interval breaks."""
        table = stack_status(self.job)
        return {
            "rows": compact_rows(table.rows),
            "cutting_angles_deg": table.cutting_angles_deg,
            "interval_breaks": table.interval_breaks,
        }

    def changed(self, touched: Sequence[str]) -> dict[str, Any]:
        """The status rows of the sections a write touched, and nothing else
        (``status`` is the whole table, one call away)."""
        wanted = set(touched)
        table = stack_status(self.job)
        return {
            "changed": compact_rows([row for row in table.rows if row["id"] in wanted]),
            "n_sections": len(self.state.slices),
            "cutting_angles_deg": table.cutting_angles_deg,
            "interval_breaks": table.interval_breaks,
        }

    def answered(self, *touched: str) -> dict[str, Any]:
        """A write's answer: ``ok`` and the rows it changed."""
        return {"status": "ok", **self.changed(list(touched))}


def pictured(result: dict[str, Any], looked: Looked) -> dict[str, Any]:
    """*result* with the pictures ``look`` drew and saved, which the door does not save again."""
    result["pictures"] = list(looked.entries)
    if looked.not_shown:
        result["not_shown"] = list(looked.not_shown)
    if looked.failed:
        result["render_failed"] = list(looked.failed)
    result[TOOL_MEDIA_PARTS_KEY] = list(looked.pictures)
    return result


def spread(records: Sequence[Any], cap: int | None) -> list[Any]:
    """At most *cap* of *records* (None: all), spread evenly over them (the
    sections a change tool pictures when the call named none)."""
    if cap is None or len(records) <= cap:
        return list(records)
    step = (len(records) - 1) / max(cap - 1, 1)
    picks = sorted({int(round(index * step)) for index in range(cap)})
    return [records[index] for index in picks]


def as_list(value: Any) -> list[Any]:
    """A model's list argument as a list (None is empty; a single item is a list of one)."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


__all__ = ["Run", "as_list", "pictured", "spread"]
