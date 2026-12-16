"""Where sections sit: positions along the slicing axis, cutting angles, and the stack's order."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


def _write_positions(
    job: Job,
    workspace: Workspace,
    positions: Iterable[tuple[object, float]],
) -> tuple[list[tuple[str, float]], list[tuple[str, float, float]], list[str]]:
    """Write each pair into the state, clamped; ``(written, clamped, unknown)``."""
    low, high = workspace.position_range
    written: list[tuple[str, float]] = []
    clamped: list[tuple[str, float, float]] = []
    unknown: list[str] = []
    for ref, requested in positions:
        record = job.state.resolve(ref)
        if record is None:
            unknown.append(str(ref))
            continue
        value = min(high, max(low, requested))
        if value != requested:
            clamped.append((record.id, requested, value))
        record.set_position(value)
        written.append((record.id, value))
    return written, clamped, unknown


def _write_angles(job: Job, workspace: Workspace, pitch_deg: float, yaw_deg: float) -> None:
    """Give the stack one plane and drop every render cached at the old angles."""
    job.state.set_angles((float(pitch_deg), float(yaw_deg)))
    workspace.render_cache.clear()


@dataclass(frozen=True)
class SectionsPositioned:
    """What :func:`position_sections` wrote: each section and the position it took, each one
    clamped into the atlas range (its id, the position asked and the one written), and the
    stack's cutting angles ``(pitch_deg, yaw_deg)`` when they were set."""

    written: list[tuple[str, float]] = field(default_factory=list)
    clamped: list[tuple[str, float, float]] = field(default_factory=list)
    cutting_angles: tuple[float, float] | None = None


def renumber(order: Sequence[Section]) -> list[str]:
    """Give *order* corrected indices 0..n-1; the ids whose index changed."""
    moved: list[str] = []
    for index, record in enumerate(order):
        if record.index_corrected != index:
            moved.append(record.id)
        record.index_corrected = index
    return moved


def order_by_position(job: Job) -> list[str]:
    """Number the stack in the order of the sections' positions; the ids moved."""
    ordered = job.state.in_order()
    return renumber(sorted(ordered, key=lambda record: record.position_mm))


def checked_request(
    job: Job,
    positions: Sequence[tuple[str, float]],
    angles: tuple[float, float] | None = None,
) -> None:
    """Refuse (``BAD_ARGUMENT``, nothing written) what :func:`position_sections` would refuse:
    a position or angle that is not finite, nothing asked, or angles asked with the positions of
    only some sections (they would move every section, which a call naming a few does not
    mean). A caller that writes something else in the same step checks here first."""
    import math

    if not all(math.isfinite(value) for _, value in positions):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message="position_mm must be finite")
    if angles is not None and not all(math.isfinite(value) for value in angles):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message="cutting angles must be finite")
    if not positions and angles is None:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message="give sections or cutting_angles")
    if angles is not None and positions and len(positions) < len(job.state.slices):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=(
                f"cutting_angles tilt the plane of all {len(job.state.slices)} sections, not "
                f"only the {len(positions)} named here: write them in a call of their own, or "
                "with every section's position. To try a tilt on one section, draw the atlas "
                "at those angles (`look` or `atlas.planes`), which writes nothing."
            ),
        )


def position_sections(
    job: Job,
    workspace: Workspace,
    positions: Sequence[tuple[str, float]],
    angles: tuple[float, float] | None = None,
) -> SectionsPositioned:
    """Set where sections sit, ``(section id, position_mm)`` pairs clamped into the atlas range,
    and the stack's cutting angles ``(pitch_deg, yaw_deg)`` (None: kept); ONE write. Afterwards
    the stack runs in the order of the positions. Refused as :func:`checked_request` refuses.
    """
    checked_request(job, positions, angles)
    before = job.snapshot()
    written, clamped, _unknown = _write_positions(job, workspace, positions)
    if angles is not None:
        _write_angles(job, workspace, *angles)
    if written:
        order_by_position(job)
    if written or angles is not None:
        job.commit(before)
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
