"""What every export shares: the stack it reads, what it wrote, the interface."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


@dataclass(frozen=True)
class Written:
    """What one export wrote (on a dry run, would write).

    Attributes
    ----------
    path
        The file or folder another program opens (the maps: the job's sections folder).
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
        The format's own facts, as its record file keeps them.
    """

    path: str = ""
    message: str = ""
    files: list[tuple[str, str]] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    written: bool = True
    seconds: float = 0.0
    facts: dict[str, Any] = field(default_factory=dict)


Progress = Callable[[int, int], None]


def quiet(_done: int, _total: int) -> None:
    """The progress of an export nobody follows."""


@dataclass(frozen=True)
class Placed:
    """The stack one export reads: *state* a copy taken under the job lock. A format that
    writes its sections one by one calls ``progress(done, total)`` before the first and after
    each."""

    job: Job
    workspace: Workspace
    state: Stack
    progress: Progress = quiet

    @property
    def persist(self) -> bool:
        """Whether the export writes its files (False: it lists them)."""
        return self.job.persist

    def warp(self, section: SectionRecord) -> tuple[DeformableRecord | None, str | None]:
        """The section's applied deformation and its stored folder, ``(None, None)`` without one;
        ``ValueError`` when the record it names cannot be read."""
        from langslice.core.stack.record_store import applied

        try:
            loaded = self.job.deformations.applied_record(self.state, section)
        except RefusedError as exc:
            raise ValueError(exc.message or str(exc)) from exc
        held = applied(self.state, section)
        return loaded, None if loaded is None or held is None else held.record or None


class ExportGroup(StrEnum):
    """Where a format takes the registration, which groups it in the window's Export panel:
    another registration program, to adjust it by hand, or a program the sections are
    analysed in."""

    ADJUST = "adjust"
    ANALYSE = "analyse"


class Exporter(Protocol):
    """One format: its name, what people read of it, and its writer.

    ``group`` says where the window's Export panel lists it (None: not listed), ``slow`` what
    people are told while a format that takes minutes is written. :meth:`write` writes the
    format from *placed* under the exports folder *out* (the maps and ``registration.json``
    belong to the job folder).
    """

    @property
    def name(self) -> str: ...

    @property
    def label(self) -> str: ...

    @property
    def about(self) -> str: ...

    @property
    def group(self) -> ExportGroup | None: ...

    @property
    def slow(self) -> str: ...

    def write(self, placed: Placed, out: Path) -> Written: ...


def placed(job: Job, workspace: Workspace, progress: Progress = quiet) -> Placed:
    """The job's stack as it stands, copied under the lock (after a sync)."""
    with job.writing():
        state = copy.deepcopy(job.state)
    return Placed(job, workspace, state, progress)


def nothing_placed(skipped: list[dict[str, str]] | None = None) -> RefusedError:
    """``PRECONDITION``: no section has a placement to write."""
    facts: dict[str, Any] = {} if skipped is None else {"skipped": skipped}
    return RefusedError(
        RefusalCode.PRECONDITION,
        "no section has a placement to write; each skipped section's reason is under "
        "skipped: place the section first",
        **facts,
    )
