"""Sections back to registrations they held before.

Every write's registrations are numbered in each section's history
(:mod:`langslice.job.steps.history`: a section's orientation, transform and
deformation, numbered per section). :func:`listing` gives a section's list
(numbering the registration it holds now when it never was, which writes no
state), each row naming its transform, the method and settings of its
deformation and the pictures the write that left it saved: what
``section.history`` reads (:mod:`langslice.library.history`). :func:`restore`
puts one registration of each section named back, as ONE undo step, the other
sections untouched: what ``job.write`` does with a history entry. A section is
refused, as its own row, when background work holds it (``BUSY``), names no
registration of the section (``NOT_FOUND``), or holds
a deformation fitted with the section at another position or cutting angles
(``STALE_INPUT``: its linear placement would not be the one it was fitted
on), or one whose record is gone (``IO_ERROR``). :func:`entry_for` is the
registration ``look`` draws a section under without writing it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from langslice.core.fits.deformation import linear_key
from langslice.core.jsonable import JsonObject
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.section import Angles, Section
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import deformation_entry, transform_entry
from langslice.job.state_file import stack_from_json
from langslice.job.steps.history import (
    HOST,
    REGISTRATION_KEYS,
    Row,
    guessed_maker,
    registration_value,
    set_head,
)
from langslice.tools.refusal import check_busy, named_section, named_sections

if TYPE_CHECKING:
    from langslice.job.job import Job


@dataclass(frozen=True)
class Listed:
    """A section's registrations, oldest first (:func:`row` each), and the
    number of the one it holds now (None when it holds none)."""

    id: str
    held: int | None
    rows: list[dict[str, Any]]


@dataclass(frozen=True)
class Restored:
    """What :func:`restore` did for one section: the registration it holds
    now, the one that replaced (None: none, or never numbered) and whether
    anything was written (False: it held that one already); or why it was
    not restored."""

    id: str
    registration: int = 0
    replaced: int | None = None
    written: bool = False
    refusal: RefusedError | None = None


@dataclass(frozen=True)
class RestoredMany:
    """What :func:`restore` did: one :class:`Restored` per section named, in
    call order, and the sections written (one undo step)."""

    rows: list[Restored]
    written: list[str]


def _where(position_mm: float | None, angles: Angles) -> str:
    place = "no position" if position_mm is None else f"{round(float(position_mm), 3)} mm"
    pitch, yaw = float(angles[0]), float(angles[1])
    return place + (f", pitch {pitch:g} deg, yaw {yaw:g} deg" if pitch or yaw else "")


def _elsewhere(state: Stack, section: Section, entry: Row) -> str | None:
    """Why *entry* cannot be put back on *section* as it stands now (its
    deformation was fitted at another position or cutting angles), else None."""
    deformation = entry.deformation
    if deformation is None:
        return None
    trial = section.model_copy(
        update={
            "flip": entry.flip,
            "rotation_deg": entry.rotation_deg,
            "transform": entry.transform,
        }
    )
    if deformation.linear_key == linear_key(state, trial):
        return None
    return (
        f"its deformation was fitted with the section at "
        f"{_where(entry.position_mm, entry.angles)}; "
        f"the section is at {_where(section.position_mm, section.angles)} now"
    )


def made_by(entry: Row) -> str:
    """Return the tool a registration's listing names.

    Parameters
    ----------
    entry
        The first line of the registration in the section's history.

    Returns
    -------
    str
        The tool whose write numbered it; for a ``host`` line (a state
        LangSlice found), what its content says made it.
    """
    return guessed_maker(entry) if entry.by == HOST else entry.by


def row(
    state: Stack,
    record: Section,
    entry: Row,
    held: int | None,
    pictures: list[int] | None = None,
) -> dict[str, Any]:
    """One registration as the listing shows it: its number, the tool that
    made it and when (:func:`made_by`; no time for one LangSlice found), its
    transform (kind and knobs,
    :func:`langslice.core.stack.status.transform_entry`), its deformation
    (method,
    steps and settings, :func:`langslice.core.stack.status.deformation_entry`),
    the
    *pictures* the write that left it saved, whether the section holds it now,
    and why it cannot be put back as the section stands."""
    transform = transform_entry(entry.transform)
    deformation = deformation_entry(entry.deformation)
    by_host = entry.by == HOST
    out: dict[str, Any] = {
        "registration": entry.registration,
        "by": made_by(entry),
        **({"at": entry.at} if entry.at and not by_host else {}),
        **({"transform": transform} if transform else {}),
        **({"deformation": deformation} if deformation else {}),
        **({"pictures": list(pictures)} if pictures else {}),
    }
    if entry.registration == held:
        out["held"] = True
    elsewhere = _elsewhere(state, record, entry)
    if elsewhere:
        out["not_here"] = elsewhere
    return out


def _resolve(job: Job, section: str) -> Section:
    record = named_section(job.state, section)
    return record


def saved_pictures(job: Job, section: str) -> dict[int, list[int]]:
    """The pictures the writes of *section*'s registrations saved: per
    registration number, the numbers of the pictures drawn by the tool that
    made it showing the section under it (``views.jsonl``'s
    ``registrations``), oldest first."""
    made = {
        cast("int", entry.registration): made_by(entry)
        for entry in job.histories.registrations(section)
    }
    found: dict[int, list[int]] = {}
    for picture in job.views.records():
        number = picture.registrations.get(section)
        if number is not None and made.get(number) == picture.tool:
            found.setdefault(int(number), []).append(picture.seq)
    return found


def listing(job: Job, section: str) -> Listed:
    """The section's registrations; the one it holds now numbered first when
    it never was. Writes no state."""
    with job.writing():
        record = _resolve(job, section)
        held = job.undo.number_registration(record)
        pictures = saved_pictures(job, record.id)
        rows = [
            row(
                job.state,
                record,
                entry,
                held,
                pictures.get(cast("int", entry.registration)),
            )
            for entry in job.histories.registrations(record.id)
        ]
        return Listed(id=record.id, held=held, rows=rows)


def _unknown(job: Job, record: Section, number: object) -> RefusedError:
    numbers = [entry.registration for entry in job.histories.registrations(record.id)]
    listed = (
        f"its registrations are {', '.join(str(n) for n in numbers)}"
        if numbers
        else "it has none listed yet"
    )
    return RefusedError(
        RefusalCode.NOT_FOUND,
        id=record.id,
        registration=number,
        registrations=numbers,
        message=f"{record.id} has no registration {number}; {listed}.",
    )


def _number(section: Section, number: object) -> int:
    """Return a registration number the model gave; ``BAD_ARGUMENT`` for
    anything but a whole number from 1.
    """
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=f"{section.id}: a registration is a number from 1; got {number!r}.",
        )
    return number


def entry_for(job: Job, section: object, number: object) -> tuple[Section, Row, int | None]:
    """``(record, entry, held)``: registration *number* of *section* as it
    can be drawn on the section as it stands (what ``look`` draws a section
    under without writing it), and the number the section holds. Refused:
    ``NOT_FOUND``,
    ``STALE_INPUT``, ``IO_ERROR``, ``BAD_ARGUMENT``."""
    record = _resolve(job, str(section))
    entry = _listed(job, record, number)
    held = job.histories.registration_number(job.state, record)
    if entry is None:
        raise _unknown(job, record, number)
    _check_entry(job, record, entry)
    return record, entry, held


def _listed(job: Job, section: Section, number: object) -> Row | None:
    """Return the first line of registration *number* of a section; None
    without one; ``BAD_ARGUMENT`` for a number that is not one.
    """
    given = _number(section, number)
    for entry in job.histories.registrations(section.id):
        if entry.registration == given:
            return entry
    return None


def _check_entry(job: Job, record: Section, entry: Row) -> None:
    """Refuse *entry* where it cannot sit on *record* as it stands."""
    elsewhere = _elsewhere(job.state, record, entry)
    if elsewhere:
        raise RefusedError(
            RefusalCode.STALE_INPUT,
            id=record.id,
            registration=entry.registration,
            message=f"Registration {entry.registration} of {record.id} cannot go back "
            f"as the section stands: {elsewhere}. Put the section back "
            "at that position and those cutting angles first.",
        )
    deformation = entry.deformation
    if (
        deformation is not None
        and not (job.layout.resolve(deformation.record or "") / "record.json").is_file()
    ):
        raise RefusedError(
            RefusalCode.IO_ERROR,
            id=record.id,
            registration=entry.registration,
            message=f"The deformation of registration {entry.registration} of "
            f"{record.id} is no longer in the job folder "
            f"({deformation.record}).",
        )


def _restore_one(job: Job, record: Section, number: object) -> Restored:
    """Put registration *number* back on *record* (the caller holds the lock
    and commits); refused as :func:`restore` says."""
    held = job.undo.number_registration(record)
    entry = _listed(job, record, number)
    if entry is None:
        raise _unknown(job, record, number)
    restored = cast("int", entry.registration)
    if held == restored:
        return Restored(id=record.id, registration=restored, replaced=held, written=False)
    changes: list[str] = []
    if (record.flip, record.rotation_deg) != (entry.flip, entry.rotation_deg):
        changes.append("orientation")
    if record.transform != entry.transform:
        changes.append("affine")
    current = registration_value(job.state, record)
    if _record_key(current) != _record_key(entry.section):
        changes.append("deformation")
    check_busy(job, [record.id])
    _check_entry(job, record, entry)
    set_head(record, {key: entry.section.get(key) for key in REGISTRATION_KEYS})
    return Restored(id=record.id, registration=restored, replaced=held, written=True)


def _record_key(registration: JsonObject | None) -> str | None:
    """Return the record key of a registration's deformation, or None."""
    deformation = None if registration is None else registration.get("deformation")
    if not isinstance(deformation, Mapping):
        return None
    key = deformation.get("key")
    return key if isinstance(key, str) else None


def restore(job: Job, sections: Any) -> RestoredMany:
    """Put back one registration of each section named (*sections*:
    ``[{"id": filename, "registration": number}]``; orientation, transform
    and deformation as the section held them), as ONE undo step (see the
    module text). A section that cannot be restored is its own row and the
    others are written; any other failure partway puts back the sections
    already changed and raises (nothing written, in memory or on disk).
    Refused, nothing written: ``BAD_ARGUMENT`` (no entries,
    an entry that is not ``{"id", "registration"}``),
    ``NOT_FOUND``."""
    entries = list(sections or [])
    if not entries or not all(
        isinstance(e, dict) and set(e) == {"id", "registration"} for e in entries
    ):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message='sections is a list of {"id": filename, '
            '"registration": number}, one per section to put back.',
        )
    with job.writing():
        state = job.state
        named = named_sections(state, [str(item["id"]) for item in entries], unique=False)
        ids = [record.id for record in named]
        doubled = sorted({name for name in ids if ids.count(name) > 1})
        if doubled:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                duplicate_ids=doubled,
                message="Name each section once.",
            )
        before = job.snapshot()
        rows: list[Restored] = []
        written: list[str] = []
        try:
            for record, item in zip(named, entries, strict=True):
                try:
                    number = cast("object", item["registration"])
                    done = _restore_one(job, record, number)
                except RefusedError as refusal:
                    rows.append(Restored(record.id, refusal=refusal))
                    continue
                rows.append(done)
                if done.written:
                    written.append(done.id)
        except BaseException:
            job.state.replace_with(stack_from_json(before))
            raise
        if written:
            job.commit(before)
        return RestoredMany(rows=rows, written=written)
