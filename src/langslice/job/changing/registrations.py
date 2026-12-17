"""Sections back to registrations they held before."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.record_store import linear_key
from langslice.core.stack.section import Angles, SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import deformation_entry, transform_entry
from langslice.job.history import Registration
from langslice.job.refusal import named_section, named_sections
from langslice.job.state_file import stack_from_json
from langslice.job.steps.history import (
    HOST,
    REGISTRATION_KEYS,
    Row,
    guessed_maker,
    set_head,
)

if TYPE_CHECKING:
    from langslice.job.job import Job


def _where(position_mm: float | None, angles: Angles) -> str:
    place = "no position" if position_mm is None else f"{round(float(position_mm), 3)} mm"
    pitch, yaw = float(angles[0]), float(angles[1])
    return place + (f", pitch {pitch:g} deg, yaw {yaw:g} deg" if pitch or yaw else "")


def _elsewhere(state: Stack, section: SectionRecord, entry: Row) -> str | None:
    """Why *entry* cannot be put back on *section* (fitted elsewhere), else None."""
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
    """Return the tool a registration's listing names."""
    return guessed_maker(entry) if entry.by == HOST else entry.by


def row(
    state: Stack,
    record: SectionRecord,
    entry: Row,
    held: int | None,
    pictures: list[int] | None = None,
) -> dict[str, Any]:
    """One registration as the listing shows it: number, tool and time, transform, deformation,
    saved *pictures*, whether the section holds it now, and why it cannot be put back."""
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


def _resolve(job: Job, section: str) -> SectionRecord:
    record = named_section(job.state, section)
    return record


def saved_pictures(job: Job, section: str) -> dict[int, list[int]]:
    """Per registration number, the pictures its tool drew of the section under it, oldest first."""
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


def listing(job: Job, section: str) -> tuple[Registration, ...]:
    """The registrations *section* held, oldest first (``section.history``); the one it holds
    now is numbered first when it never was."""
    with job.writing():
        record = _resolve(job, section)
        held = job.journal.number_registration(record)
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
    return tuple(
        Registration(
            id=record.id,
            number=int(listed["registration"]),
            by=str(listed["by"]),
            at=str(listed.get("at") or ""),
            transform=dict(listed.get("transform") or {}),
            deformation=dict(listed.get("deformation") or {}),
            held=bool(listed.get("held")),
            not_here=str(listed.get("not_here") or ""),
            pictures=tuple(int(n) for n in listed.get("pictures") or ()),
        )
        for listed in rows
    )


def _unknown(job: Job, record: SectionRecord, number: object) -> RefusedError:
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


def _number(section: SectionRecord, number: object) -> int:
    """Return the registration number given; ``BAD_ARGUMENT`` unless a whole number from 1."""
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=f"{section.id}: a registration is a number from 1; got {number!r}.",
        )
    return number


def entry_for(job: Job, section: object, number: object) -> tuple[SectionRecord, Row, int | None]:
    """``(record, entry, held)``: registration *number* as ``look`` draws the section under it, and
    the number the section holds. Refused: ``NOT_FOUND``, ``STALE_INPUT``, ``IO_ERROR``,
    ``BAD_ARGUMENT``."""
    record = _resolve(job, str(section))
    entry = _listed(job, record, number)
    held = job.histories.registration_number(job.state, record)
    if entry is None:
        raise _unknown(job, record, number)
    _check_entry(job, record, entry)
    return record, entry, held


def _listed(job: Job, section: SectionRecord, number: object) -> Row | None:
    """Return the first line of registration *number*; None without one."""
    given = _number(section, number)
    for entry in job.histories.registrations(section.id):
        if entry.registration == given:
            return entry
    return None


def _check_entry(job: Job, record: SectionRecord, entry: Row) -> None:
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


def _restore_one(job: Job, record: SectionRecord, number: object) -> bool:
    """Put registration *number* back on *record*; whether anything changed (False: it held that
    one already). The caller holds the lock and commits."""
    held = job.journal.number_registration(record)
    entry = _listed(job, record, number)
    if entry is None:
        raise _unknown(job, record, number)
    if held == entry.registration:
        return False
    _check_entry(job, record, entry)
    set_head(record, {key: entry.section.get(key) for key in REGISTRATION_KEYS})
    return True


def restore(job: Job, entries: Sequence[Registration]) -> list[dict[str, Any]]:
    """Put back each registration of *entries* (entries of ``section.history``) as ONE write;
    one reply row per entry. Orientation, transform and deformation come back as the section
    held them. An entry that cannot be put back is its own row and the others are written; any
    other failure partway puts back the sections already changed and raises. Refused, nothing
    written: ``BAD_ARGUMENT`` (a section named twice), ``NOT_FOUND``.
    """
    with job.writing():
        state = job.state
        named = named_sections(state, [entry.id for entry in entries], unique=False)
        ids = [record.id for record in named]
        doubled = sorted({name for name in ids if ids.count(name) > 1})
        if doubled:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                duplicate_ids=doubled,
                message="Name each section once.",
            )
        before = job.snapshot()
        rows: list[dict[str, Any]] = []
        written = False
        try:
            for record, entry in zip(named, entries, strict=True):
                try:
                    changed = _restore_one(job, record, entry.number)
                except RefusedError as refusal:
                    rows.append(refusal.payload(section_id=record.id))
                    continue
                written = written or changed
                rows.append(
                    {"id": record.id, "status": "ok", "registration": entry.number}
                    | ({} if changed else {"unchanged": True})
                )
        except BaseException:
            job.state.replace_with(stack_from_json(before))
            raise
        if written:
            job.commit(before)
        return rows
