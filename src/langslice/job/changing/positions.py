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
    """What :func:`position_sections` wrote: each section and the position it took, each one
    clamped into the atlas range (its id, the position asked and the one written), and the
    stack's cutting angles ``(pitch_deg, yaw_deg)`` when they were set."""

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
    """Set where sections sit, ``(section id, position_mm)`` pairs clamped into the atlas range,
    and the stack's cutting angles ``(pitch_deg, yaw_deg)`` (None: kept); ONE write. Afterwards
    the stack runs in the order of the positions. An id the stack lacks is skipped. Refused,
    nothing written, for a position or angle that is not finite, or nothing asked.
    """
    if not all(math.isfinite(value) for _, value in positions):
        raise RefusedError(message="position_mm must be finite")
    if angles is not None and not all(math.isfinite(value) for value in angles):
        raise RefusedError(message="cutting angles must be finite")
    if not positions and angles is None:
        raise RefusedError(message="give sections or cutting_angles")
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


SAME_POSITION_MM = 0.02


def distinct_positions(values: Sequence[float]) -> list[float]:
    """Return the positions *values* (mm) in order, each once (within :data:`SAME_POSITION_MM`)."""
    out: list[float] = []
    for value in values:
        if all(abs(value - kept) > SAME_POSITION_MM for kept in out):
            out.append(value)
    return out
