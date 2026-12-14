"""A script's ``job.context``: what it may read and write.

One :class:`ToolContext` lives as long as its job handle
(:class:`langslice.handle.script_context.ScriptContext`). Who is calling is a
:class:`Caller`: a script (:meth:`Caller.script`). Reads give plain
data in LangSlice's documented units and frames; writes go through the same
operations the native tools use (``tools.positions``, ``tools.transforms``,
``tools.deformable``, ``tools.damage``), so every write is one undo step that
checkpoints the state and rewrites ``registration.json``, and a proposal whose
section changed since its digest was taken is refused (``STALE_INPUT``). A
script writes any property.

A context gives the job's things: ``atlas``
(:class:`~langslice.library.atlas.Atlas`: its planes, regions and volumes),
``sections`` and ``section(name)``
(:class:`~langslice.library.section.Section`: one section's facts, images,
fit grid and points, and the proposals made for it:
:class:`~langslice.library.proposal.Proposal`, a method's result as LangSlice
stores it, not written). Its parts hold what is done with them: ``exchange``
(:class:`~langslice.library.exchange.Exchange`: the files of engines and programs
outside LangSlice), ``writes`` (:class:`~langslice.library.writes.Writes`:
``writes.write(proposals)``) and ``pictures``
(:class:`~langslice.library.pictures.Pictures`). The context itself has what
is about the call: ``tool``, ``spec``, ``job_dir`` and ``call``.
"""

from __future__ import annotations

import copy
import types
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.library.atlas import Atlas
from langslice.library.caller import Call, Caller
from langslice.library.exchange import Exchange
from langslice.library.pictures import Pictures
from langslice.library.section import Grids, Reach, Records, Section, section_of
from langslice.library.writes import Writes

if TYPE_CHECKING:
    from langslice.tools.run import Run


class ToolContext:
    """What a script can read and write (see the module text).

    Parameters
    ----------
    run
        The run the call belongs to: its job, workspace and spec.
    caller
        Who the context works for: a script.
    call
        The call's id, which the layers and records it makes keep.
    """

    def __init__(self, run: Run, caller: Caller, call: str) -> None:
        self._run = run
        self._caller = caller
        self._call = Call(caller, call)
        self._records = Records(run, caller)
        grids = Grids(run, self._records)
        self._reach = Reach(run, self._records, grids, self._call)
        self.atlas = Atlas(run, self._records)
        self.exchange = Exchange(self._reach, self.section)
        self.writes = Writes(self._reach)
        self.pictures = Pictures(self._reach)

    @property
    def sections(self) -> list[Section]:
        """Every section of the job as it stands now, in stack order
        (:class:`~langslice.library.section.Section`)."""
        self._records.fresh()
        return [section_of(self._reach, record) for record in self._run.state.in_order()]

    def section(self, name: object) -> Section:
        """One section as it stands now, by filename (the extension may be
        left off): its facts, and what reads its images, its fit grid, its
        atlas plane and its points (:class:`~langslice.library.section.Section`).
        ``NOT_FOUND`` for a name the job does not hold."""
        return section_of(self._reach, self._records.get(name))

    @property
    def call(self) -> str:
        """The call's id."""
        return self._call.id

    @property
    def tool(self) -> str:
        """The tool's name (``script`` for a script)."""
        return self._caller.name

    @property
    def spec(self) -> Mapping[str, Any]:
        """The job's spec (``JobSpec.to_dict``), read-only."""
        return types.MappingProxyType(copy.deepcopy(self._run.spec.to_dict()))

    @property
    def job_dir(self) -> Path:
        """The job folder."""
        return Path(self._run.job.folder)
