"""Ending the run: the final write and the ``submit`` tool."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langslice.core.refusal import RefusedError
from langslice.core.stack.stack import break_ids, named_sections, normalize_to_atlas_order
from langslice.job.exports.formats import write_stack
from langslice.job.library_copy import write_library_patch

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
    """End the run in one write that refuses nothing: the *interval_breaks* (the sections
    after each gap), the corrected order turned the atlas way (noted), the non-blank *notes*
    and ``submit: <summary>``, ``submitted``. Then, with *workspace*, the stack's exports
    (QUINT and ``registration.json``; a failure is logged and the submit stands), and
    ``logs/partial`` (the engine calls' candidates, kept only while a call runs) goes."""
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
    if workspace is not None and job.persist:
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
