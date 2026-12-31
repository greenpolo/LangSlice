"""The ``status`` tool: the stack as it stands, as data. Writes nothing.

:func:`stack_status` is the table every write's reply quotes rows of.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from langslice.core.sections import images as section_images
from langslice.core.stack.stack import break_ids
from langslice.core.stack.status import Angles, StatusRow, stack_angles_entry, status_rows

if TYPE_CHECKING:
    from langslice.job.job import Job
    from langslice.job.run import Run


@dataclass(frozen=True)
class StackStatus:
    """The stack as it stands: one row per section in corrected order, the cutting angles and the
    interval breaks (the filenames of the sections after each gap).

    ``cutting_angles_deg`` is the stack's ``{"pitch", "yaw"}``, or ``"per section"`` when the
    sections' angles differ (each row then carries its own).
    """

    rows: list[StatusRow]
    cutting_angles_deg: Angles | Literal["per section"]
    interval_breaks: list[str]


def stack_status(job: Job) -> StackStatus:
    """The status table. A section the user gave a damage note (``inputs.damaged``: a note, not
    damage) carries ``damage_by_user: true``."""
    state = job.state
    rows = status_rows(state, frozenset(job.host_damaged))
    return StackStatus(
        rows=rows, cutting_angles_deg=stack_angles_entry(state), interval_breaks=break_ids(state)
    )


def raw_channels(run: Run) -> list[str] | dict[str, list[str]]:
    """The raw channels for ``status``: one list when every section shares them, else per file."""
    named = {
        record.id: section_images.raw_names(run.workspace, record.id)
        for record in run.job.state.in_order()
    }
    distinct = {tuple(names) for names in named.values()}
    return list(next(iter(distinct))) if len(distinct) == 1 else named


def can_change(run: Run) -> list[str]:
    """What this run asks the agent to change, in words (``status``)."""
    spec = run.spec
    out: list[str] = []
    if spec.has("position"):
        out.append("positions (the order follows them)")
    if spec.has("position") or (spec.has("transform") and spec.transform.angles):
        out.append("cutting angles")
    if spec.has("transform"):
        out += ["orientation and mirroring", "in-plane transforms"]
    out.append("damaged regions")
    if spec.has("nonlinear"):
        out.append(
            "deformations (landmark pairs by set_landmarks, applied by landmark_triangulation)"
        )
    return out
