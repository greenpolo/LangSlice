"""Where sections sit: positions along the slicing axis, cutting angles, and the stack's order."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langslice.core.refusal import RefusedError
from langslice.core.stack.section import WRITTEN

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


@dataclass(frozen=True)
class SectionsPositioned:
    """What :func:`position_sections` wrote: ``(id, position)`` pairs, the clamped ones ``(id,
    asked, written)``, and the stack's cutting angles when set."""

    written: list[tuple[str, float]] = field(default_factory=list)
    clamped: list[tuple[str, float, float]] = field(default_factory=list)
    cutting_angles: tuple[float, float] | None = None


def order_by_position(job: Job) -> list[str]:
    """Number the stack in the order of the sections' positions; the ids moved."""
    moved: list[str] = []
    ordered = sorted(job.state.in_order(), key=lambda record: record.position_mm)
    for index, record in enumerate(ordered):
        if record.index_corrected != index:
            moved.append(record.id)
        record.index_corrected = index
    return moved


def position_sections(
    job: Job,
    workspace: Workspace,
    positions: Sequence[tuple[str, float]],
    angles: tuple[float, float] | None = None,
) -> SectionsPositioned:
    """Set ``(section id, position_mm)`` pairs (clamped into the atlas range; an unknown id
    skipped) and the stack's cutting angles (None: kept) as one write, the stack then in
    position order; refused for a value that is not finite, or nothing asked."""
    if not all(math.isfinite(value) for _, value in positions):
        raise RefusedError("position_mm must be finite")
    if angles is not None and not all(math.isfinite(value) for value in angles):
        raise RefusedError("cutting angles must be finite")
    if not positions and angles is None:
        raise RefusedError("give sections or cutting_angles")
    low, high = workspace.position_range
    written: list[tuple[str, float]] = []
    clamped: list[tuple[str, float, float]] = []
    for ref, requested in positions:
        record = job.state.resolve(ref)
        if record is None:
            continue
        value = min(high, max(low, requested))
        if value != requested:
            clamped.append((record.id, requested, value))
        record.position_mm, record.position_source = float(value), WRITTEN
        written.append((record.id, value))
    if angles is not None:
        job.state.set_angles((float(angles[0]), float(angles[1])))
        workspace.render_cache.clear()
    if written:
        order_by_position(job)
    if written or angles is not None:
        job.commit()
    return SectionsPositioned(
        written=written,
        clamped=clamped,
        cutting_angles=None if angles is None else job.state.stack_angles,
    )
