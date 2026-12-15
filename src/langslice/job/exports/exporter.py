"""What every export shares: the stack it reads, what it wrote, the interface.

An export reads a :class:`Placed`: a copy of the job's stack taken under the
job lock (:func:`placed`), with the job (its folder, its deformation store,
whether it persists anything) and its workspace (atlas and section files).
Each format is one :class:`Exporter` in its own module, listed in
:data:`langslice.job.exports.formats.EXPORTERS`, and answers a
:class:`Written`. Nothing in the state changes; a job that persists nothing
(``Job.persist`` False, a dry run) writes nothing and lists what it would
write.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.deformation import DeformationRef
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


@dataclass(frozen=True)
class Written:
    """What one export wrote (on a dry run, would write).

    Attributes
    ----------
    path
        The file or folder another program opens; blank for the maps.
    message
        What it holds, for people.
    files
        ``(path, kind)`` of each file.
    sections
        The sections written.
    skipped
        ``{"id", "reason"}`` per section left out.
    written
        Whether the files were written.
    seconds
        How long the export took.
    facts
        The format's own facts, as its record file keeps them (ABBA:
        ``warped``, ``warp_error_um``, ``landmarks``; DMC-BrainMap:
        ``warps_left_out``, ``channel``, ``section_image``; the maps:
        ``full_resolution``, ``circular``, ``cells_skipped``).
    """

    path: str = ""
    message: str = ""
    files: list[tuple[str, str]] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    written: bool = True
    seconds: float = 0.0
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Placed:
    """The stack one export reads: *state* a copy taken under the job lock."""

    job: Job
    workspace: Workspace
    state: Stack

    @property
    def persist(self) -> bool:
        """Whether the export writes its files (False: it lists them)."""
        return self.job.persist

    def warp(self, section: Section) -> tuple[DeformableRecord | None, str | None]:
        """The section's applied deformation and its stored folder (:func:`applied_warp`)."""
        return applied_warp(self.job, self.state, section)


class Exporter(Protocol):
    """One format: its name, what people read of it, and its writer.

    ``menu`` says whether the window's Export menu offers it, ``slow`` what
    people are told while a format that takes minutes is written.
    :meth:`write` writes the format from *placed* under the exports folder
    *out* (the maps and ``registration.json`` belong to the job folder).
    Options are the exporter's own fields, given by
    :func:`langslice.job.exports.formats.export`.
    """

    @property
    def name(self) -> str: ...

    @property
    def label(self) -> str: ...

    @property
    def about(self) -> str: ...

    @property
    def menu(self) -> bool: ...

    @property
    def slow(self) -> str: ...

    def write(self, placed: Placed, out: Path) -> Written: ...


def placed(job: Job, workspace: Workspace) -> Placed:
    """The job's stack as it stands, copied under the lock (after a sync)."""
    with job.writing():
        state = copy.deepcopy(job.state)
    return Placed(job, workspace, state)


def applied_deformation(state: Stack, section: Section) -> DeformationRef | None:
    """The section's deformation as it stands on its current placement, or None."""
    from langslice.core.stack.record_store import linear_key

    held = section.deformation
    if held is None or held.linear_key != linear_key(state, section):
        return None
    return held


def applied_warp(
    job: Job, state: Stack, section: Section
) -> tuple[DeformableRecord | None, str | None]:
    """The section's applied deformation record (None: linear) and its
    stored folder; ``ValueError`` when one is applied but cannot be read."""
    held = applied_deformation(state, section)
    if held is None:
        return None, None
    try:
        loaded = job.deformations.get(section.id, held.key or "")
    except RefusedError as exc:
        raise ValueError(exc.message or str(exc)) from exc
    if loaded is None:
        raise ValueError("its applied deformation record cannot be read")
    return loaded, held.record or None


def nothing_placed(skipped: list[dict[str, str]] | None = None) -> RefusedError:
    """``PRECONDITION``: no section has a placement to write."""
    facts: dict[str, Any] = {} if skipped is None else {"skipped": skipped}
    return RefusedError(
        RefusalCode.PRECONDITION,
        "no section has a placement to write; each skipped section's reason is under "
        "skipped: place the section first",
        **facts,
    )
