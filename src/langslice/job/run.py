"""What every part of one open job shares: the job, the workspace, its settings and the largest
picture its door draws."""

from __future__ import annotations

from dataclasses import dataclass

from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.job.job import Job
from langslice.job.settings.spec import JobSpec


@dataclass
class Run:
    """One open job, as its sections, atlas, writes and pictures reach it."""

    job: Job
    workspace: Workspace
    spec: JobSpec
    max_view_edge: int

    @property
    def state(self) -> Stack:
        return self.job.state
