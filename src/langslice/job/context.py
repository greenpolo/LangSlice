"""A script's ``job.context``: what it may read and write."""

from __future__ import annotations

import copy
import types
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.job.atlas import Atlas
from langslice.job.caller import SCRIPT_CALLER, Call
from langslice.job.exchange import Exchange
from langslice.job.pictures import Pictures
from langslice.job.section import Reach, Records, Section, section_of
from langslice.job.writes import Writes

if TYPE_CHECKING:
    from langslice.job.run import Run


class ToolContext:
    """What a script can read and write: the job's sections, its atlas, files in and out
    (``exchange``), writes and pictures."""

    def __init__(self, run: Run, call: str) -> None:
        self._run = run
        self._call = Call(call)
        self._records = Records(run)
        self._reach = Reach(run, self._records, self._call)
        self.atlas = Atlas(run, self._records)
        self.exchange = Exchange(self._reach, self.section)
        self.writes = Writes(self._reach)
        self.pictures = Pictures(self._reach)

    @property
    def sections(self) -> list[Section]:
        """Every section of the job as it stands now, in stack order
        (:class:`~langslice.job.section.Section`)."""
        self._records.fresh()
        return [section_of(self._reach, record) for record in self._run.state.in_order()]

    def section(self, name: object) -> Section:
        """One section as it stands now, by filename (the extension may be left off): its
        facts, and what reads its images, its fixed image grid, its atlas plane and its points
        (:class:`~langslice.job.section.Section`). ``NOT_FOUND`` for a name the job does not
        hold.
        """
        return section_of(self._reach, self._records.get(name))

    @property
    def call(self) -> str:
        """The call's id."""
        return self._call.id

    @property
    def tool(self) -> str:
        """The tool's name (``script`` for a script)."""
        return SCRIPT_CALLER

    @property
    def spec(self) -> Mapping[str, Any]:
        """The job's spec (``JobSpec.to_dict``), read-only."""
        return types.MappingProxyType(copy.deepcopy(self._run.spec.to_dict()))

    @property
    def job_dir(self) -> Path:
        """The job folder."""
        return Path(self._run.job.folder)
