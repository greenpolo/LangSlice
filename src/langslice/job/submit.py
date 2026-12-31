"""Ending the run: the final write and the ``submit`` tool."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langslice.core.refusal import RefusedError
from langslice.core.stack.stack import break_ids, normalize_to_atlas_order
from langslice.job.library_patch import write_library_patch
from langslice.job.refusal import named_sections

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

logger = logging.getLogger(__name__)

REVERSED_NOTE = "submit: corrected order reversed to run the atlas way"


@dataclass(frozen=True)
class Submitted:
    """What :func:`submit` wrote."""

    summary: str
    notes: list[str] = field(default_factory=list[str])
    interval_breaks: list[str] = field(default_factory=list[str])
    reversed: bool = False


def submit(
    job: Job,
    *,
    summary: str = "",
    notes: Sequence[str] = (),
    interval_breaks: Sequence[str] = (),
    workspace: Workspace | None = None,
) -> Submitted:
    """End the run: ONE write. Nothing is refused: what the registration holds is what it is.

    The write: the interval breaks (*interval_breaks*: the filenames of the sections after
    each gap; kept as corrected indices, sorted, unique), the corrected order reversed when it
    runs against the atlas (a convention, not an inference: noted, never asked of the agent),
    the non-blank *notes* and a ``submit: <summary>`` note, ``submitted``. Then every queued
    picture is written to the job folder before this returns, and, with *workspace*, the
    stack's exports (:func:`langslice.job.exports.formats.write_stack`: QuickNII, VisuAlign,
    ``registration.json``; a failure there is logged, the submit stands). The per-section
    maps are not written: the ``export_maps`` verb writes them on demand. Last,
    ``logs/partial`` goes: engine calls keep each finished candidate there only so a script
    can read them while the call runs, and a job kept them up to 4 GiB after its end.
    """
    named = named_sections(job.state, interval_breaks, unique=False)
    state = job.state
    state.interval_breaks = sorted({record.index_corrected for record in named})
    reversed_order = bool(normalize_to_atlas_order(state))
    if reversed_order:
        state.notes.append(REVERSED_NOTE)
    clean_notes = [note.strip() for note in notes if note.strip()]
    state.notes.extend(clean_notes)
    summary_text = summary.strip()
    if summary_text:
        state.notes.append(f"submit: {summary_text}")
    state.submitted = True
    job.commit()
    job.views.flush()
    if workspace is not None and job.persist:
        from langslice.job.exports.formats import write_stack

        try:
            write_stack(job, workspace)
        except (RefusedError, OSError, ValueError):
            logger.warning("Could not write the exports at submit", exc_info=True)
    if job.persist:
        write_library_patch(job.layout.logs_dir, job.folder)
        shutil.rmtree(job.layout.partial_dir, ignore_errors=True)
    return Submitted(
        summary=summary_text,
        notes=clean_notes,
        interval_breaks=break_ids(state),
        reversed=reversed_order,
    )
