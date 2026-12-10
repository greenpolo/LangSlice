"""Where sections sit: positions along the slicing axis, the cutting angles,
and the stack's order, which follows the positions.

:func:`position_sections` is the write (one undo step); the tool's function
(``position_sections_tool``) adds its rows and the positioning picture of what
it wrote.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from langslice.core.refusal import RefusalCode, Refused
from langslice.tools.refusal import check_frozen

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


def _write_positions(
    job: Job,
    workspace: Workspace,
    positions: Iterable[tuple[object, float]],
) -> tuple[list[tuple[str, float]], list[tuple[str, float, float]], list[str]]:
    """Write each pair into the state, clamped; ``(written, clamped, unknown)``.
    No undo step: :func:`position_sections` takes it."""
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
    """Give the stack one plane and drop every render cached at the old angles.
    No undo step."""
    job.state.set_angles((float(pitch_deg), float(yaw_deg)))
    workspace.render_cache.clear()


@dataclass(frozen=True)
class SectionsPositioned:
    """What :func:`position_sections` wrote."""

    written: list[tuple[str, float]] = field(default_factory=list)
    clamped: list[tuple[str, float, float]] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    position_range: tuple[float, float] = (0.0, 0.0)
    cutting_angles: dict[str, float] | None = None
    order: list[str] = field(default_factory=list)
    reordered: list[str] = field(default_factory=list)

    @property
    def touched(self) -> list[str]:
        return [section_id for section_id, _value in self.written]


def renumber(order: Sequence[Section]) -> list[str]:
    """Give *order* corrected indices 0..n-1; the ids whose index changed.

    Only ``index_corrected`` moves; positions and transforms stay where they
    are. No undo step.
    """
    moved: list[str] = []
    for index, record in enumerate(order):
        if record.index_corrected != index:
            moved.append(record.id)
        record.index_corrected = index
    return moved


def order_by_position(job: Job) -> list[str]:
    """Number the stack in the order of the sections' positions; the ids moved.

    The sections run by increasing position (ties keep their order). No
    undo step.
    """
    ordered = job.state.in_order()
    return renumber(sorted(ordered, key=lambda record: record.position_mm))


def checked_request(
    job: Job,
    sections: Iterable[Any],
    cutting_angles: Any = None,
) -> tuple[list[tuple[object, float]], tuple[float, float] | None]:
    """The positions and cutting angles :func:`position_sections` would
    write, read from its arguments, or its whole-call refusal: a caller that
    writes something else in the same step checks here first, so a refusal
    leaves that write undone too."""
    import math

    pairs: list[tuple[object, float]] = []
    entries = list(sections) if sections is not None else []
    for entry in entries:
        if not isinstance(entry, Mapping) or "id" not in entry:
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                message="each section is {id, position_mm}",
            )
        given = cast("Mapping[str, object]", entry).get("position_mm")
        if not isinstance(given, (int, float, str)):
            raise Refused(RefusalCode.BAD_ARGUMENT, message="position_mm must be a number")
        try:
            value = float(given)
        except ValueError:
            raise Refused(
                RefusalCode.BAD_ARGUMENT, message="position_mm must be a number"
            ) from None
        if not math.isfinite(value):
            raise Refused(RefusalCode.BAD_ARGUMENT, message="position_mm must be finite")
        pairs.append((entry["id"], value))
    angles: tuple[float, float] | None = None
    if cutting_angles is not None:
        try:
            angles = (
                float(cutting_angles["pitch_deg"]),
                float(cutting_angles["yaw_deg"]),
            )
        except (TypeError, ValueError, KeyError):
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                message="cutting_angles is {pitch_deg, yaw_deg}",
            ) from None
        if not all(math.isfinite(value) for value in angles):
            raise Refused(RefusalCode.BAD_ARGUMENT, message="cutting angles must be finite")
    if not pairs and angles is None:
        raise Refused(RefusalCode.BAD_ARGUMENT, message="give sections or cutting_angles")
    if angles is not None and pairs and len(pairs) < len(job.state.slices):
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            message=(
                f"cutting_angles tilt the plane of all {len(job.state.slices)} sections, not "
                f"only the {len(pairs)} named here: write them in a call of their own, or with "
                "every section's position."
                + job.spec.tools_on.say(
                    "grep_atlas_view",
                    " To try a tilt on one section, draw the atlas at those angles with "
                    "grep_atlas_view, which writes nothing.",
                )
            ),
        )
    if pairs:
        named = [
            record.id for ref, _value in pairs if (record := job.state.resolve(ref)) is not None
        ]
        check_frozen(job, named, "position")
    if angles is not None:
        check_frozen(job, [record.id for record in job.state.slices], "angles")

    return pairs, angles


def position_sections(
    job: Job,
    workspace: Workspace,
    sections: Iterable[Any],
    cutting_angles: Any = None,
) -> SectionsPositioned:
    """Set where sections sit and the stack's cutting angles; ONE undo step.

    *sections* is a list of ``{"id", "position_mm"}`` (an id is a filename,
    ``Stack.resolve``; values are clamped into the atlas range
    (``workspace.position_range``) and reported) and *cutting_angles* ``{"pitch_deg",
    "yaw_deg"}`` for the whole stack, or None. Afterwards the stack runs in
    the order of the positions (:func:`order_by_position`); the answer lists
    that order. Either part may be left out; nothing written commits nothing.

    Refused, nothing written: ``BAD_ARGUMENT`` (an entry that is not an id with a
    finite number, angles that are not two finite numbers, nothing asked, angles
    asked together with the positions of only some sections: they would move
    every section, which a call naming a few does not mean), and
    ``FROZEN`` (a section named has its position frozen, or the angles are
    asked while any section has its cutting angles frozen: the angles are one
    plane for the whole stack; a task that is off freezes what it supplies, the
    positions without Positioning, the angles without Positioning or
    ``transform.angles``). A frozen position does not stop the angles, nor
    frozen angles the positions. Unknown ids are reported (``unknown``), the
    rest written. The tool door draws the picture of what was written
    (:func:`langslice.tools.looking.look.show_result`).
    """
    pairs, angles = checked_request(job, sections, cutting_angles)
    low, high = workspace.position_range
    before = job.snapshot()
    written, clamped, unknown = _write_positions(job, workspace, pairs)
    if angles is not None:
        _write_angles(job, workspace, *angles)
    reordered = order_by_position(job) if written else []
    if written or angles is not None:
        job.commit(before)
    cutting = None
    if angles is not None:
        pitch, yaw = job.state.stack_angles
        cutting = {"pitch": pitch, "yaw": yaw}
    return SectionsPositioned(
        written=written,
        clamped=clamped,
        unknown=unknown,
        position_range=(low, high),
        cutting_angles=cutting,
        order=[record.id for record in job.state.in_order()],
        reordered=reordered,
    )


SAME_POSITION_MM = 0.02


def distinct_positions(values: Sequence[float]) -> list[float]:
    """Return *values* in order, each once (within :data:`SAME_POSITION_MM`).

    Parameters
    ----------
    values
        Positions along the slicing axis, in mm.

    Returns
    -------
    list of float
        The positions a positioning picture draws an atlas plane at.
    """
    out: list[float] = []
    for value in values:
        if all(abs(value - kept) > SAME_POSITION_MM for kept in out):
            out.append(value)
    return out
