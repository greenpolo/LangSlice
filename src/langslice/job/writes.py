"""A script's writes (``job.write``): registrations and the stack's cutting angles, one write.
A registration whose section changed since its digest is refused on its row."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from langslice.core.refusal import RefusedError
from langslice.core.stack.deformation import flag_words
from langslice.core.stack.stack import unknown_sections
from langslice.job.folder.events import ScriptWrite
from langslice.job.registration import (
    REGISTRATIONS,
    AffineFit,
    FieldFit,
    Move,
    Registration,
    Registrations,
    is_current,
    stale_refusal,
)
from langslice.runtime.machine import io_threads

if TYPE_CHECKING:
    from langslice.job.changing.warps import MappedWarp
    from langslice.job.registration import Failed
    from langslice.job.section import Reach

WRITE_REPR_REFUSALS = 3
"""How many refused rows a printed :class:`WriteResult` names; ``.reply()`` holds them all."""

Row = dict[str, Any]


@dataclass
class WriteResult:
    """What a write did: ``rows``, one per registration asked in the order given, ``status``
    ``ok`` or ``error`` with its ``message``; ``written`` the ids written; ``details`` the
    stack's ``angles`` and the deformations the write cleared. A write refused whole raises
    ``RefusedError`` and writes nothing."""

    written: list[str] = field(default_factory=list[str])
    rows: list[Row] = field(default_factory=list[Row])
    details: dict[str, Any] = field(default_factory=dict[str, Any])

    @property
    def ok(self) -> bool:
        """Whether every row was written."""
        return all(row.get("status") == "ok" for row in self.rows)

    def failed(self) -> list[Row]:
        """The rows that were not written."""
        return [row for row in self.rows if row.get("status") != "ok"]

    def __repr__(self) -> str:
        failed = self.failed()
        shown = [
            f"{row.get('id')}: {row.get('message', '')}".rstrip()
            for row in failed[:WRITE_REPR_REFUSALS]
        ]
        more = len(failed) - len(shown)
        tail = "; ".join(shown) + (f"; {more} more" if more > 0 else "")
        return f"WriteResult({len(self.written)} written, {len(failed)} not" + (
            f": {tail})" if tail else ")"
        )

    def reply(self) -> dict[str, Any]:
        """The result as reply fields: ``written`` and ``rows``."""
        return {"written": list(self.written), "rows": [dict(row) for row in self.rows]}


class Writes:
    """Write registrations, each call one write."""

    def __init__(self, reach: Reach) -> None:
        self._reach = reach
        self._run = reach.run

    @contextlib.contextmanager
    def writing(self) -> Iterator[Self]:
        """Hold the job's write block around several writes: the state files they change are
        saved once, as the block ends."""
        with self._run.job.writing():
            yield self

    def write(
        self, registrations: Sequence[Registration], *, angles: Sequence[float] | None = None
    ) -> WriteResult:
        """Write *registrations* as one write: ``job.write``.

        The positions land first (clamped into the atlas range and reported; the stack then
        runs in their order), then the cutting angles, the transforms and the deformations (a
        later change to a section's placement clears its deformation). *angles* ``(pitch_deg,
        yaw_deg)`` sets one plane for every section. A registration held at a candidate plane
        writes that plane too: its position, unless the call moves that section itself, and
        its angles for that section alone (refused on its row when *angles* differ).

        One row per registration, in order: ``ok``, or why it was not written (its section
        changed since its digest, no such section). A deformation that raised flags says
        ``flagged`` on its row. A batch an engine returned adds a row with the first refusal of
        each section it holds no registration for. Refused whole, nothing written: an entry
        that is not a registration, a registration of another job's section.
        """
        asked = list(registrations)
        for at, item in enumerate(asked):
            if not isinstance(item, REGISTRATIONS):
                raise RefusedError(
                    f"entry {at} is a {type(item).__name__}, which a write cannot hold: a write "
                    "takes registrations (section.placed_at, transform_from, deformation_from, "
                    "an engine's Registrations); nothing was written",
                )
        here = Path(self._run.job.layout.folder).resolve()
        foreign = sorted(
            {item.id for item in asked if Path(item.reach.run.job.layout.folder).resolve() != here}
        )
        if foreign:
            raise RefusedError(
                f"registrations of another job's sections ({', '.join(foreign)}): "
                "write each with its own job's write",
            )
        tilt = None if angles is None else (float(angles[0]), float(angles[1]))
        result = self._write(asked, tilt)
        if result.written:
            self._run.job.layout.log(
                ScriptWrite(
                    property=tuple(_properties(asked, tilt)),
                    sections=tuple(result.written),
                    notes={r.id: r.note for r in asked if r.note and r.id in result.written},
                    argv0=str(sys.argv[0]) if sys.argv else "",
                )
            )
        for failure in _failed_alone(registrations, asked):
            result.rows.append(failure.refusal.payload(section_id=failure.section))
        return result

    def _write(self, asked: list[Registration], tilt: tuple[float, float] | None) -> WriteResult:
        from langslice.job.changing import positions

        job, workspace = self._run.job, self._run.workspace
        rows: list[Row] = [{"id": item.id} for item in asked]
        result = WriteResult(rows=rows)
        with job.writing():
            state = job.state
            open_rows: list[int] = []
            for at, item in enumerate(asked):
                refusal = None
                if state.by_id(item.id) is None:
                    refusal = unknown_sections(state, [item.id])
                elif not is_current(item, state):
                    refusal = stale_refusal()
                elif _angles_differ(item, tilt):
                    refusal = _angles_refusal(item)
                if refusal is None:
                    open_rows.append(at)
                else:
                    rows[at] = refusal.payload(section_id=item.id)
            warps = _built([at for at in open_rows if isinstance(asked[at], FieldFit)], asked, rows)
            moved = _moves(asked, open_rows)
            if moved or tilt is not None:
                done = positions.position_sections(job, workspace, list(moved.items()), tilt)
                clamped = {name: asked_mm for name, asked_mm, _used in done.clamped}
                for name, used in done.written:
                    for at in open_rows:
                        if asked[at].id == name and asked[at].position_mm is not None:
                            rows[at] |= {"status": "ok", "position_mm": round(float(used), 4)}
                            if name in clamped:
                                rows[at]["clamped_from_mm"] = round(float(clamped[name]), 4)
                    result.written.append(name)
                if done.cutting_angles is not None:
                    result.details["angles"] = list(done.cutting_angles)
            changed = False
            for at in open_rows:
                item = asked[at]
                record = job.state.by_id(item.id)
                assert record is not None
                turned = None if tilt is not None else _new_angles(item, record.angles)
                if turned is not None:
                    record.angles = turned
                    workspace.render_cache.clear()
                    rows[at] |= {"status": "ok", "angles": list(turned)}
                if isinstance(item, AffineFit):
                    record.transform = item.transform
                    rows[at] |= {"status": "ok"}
                if turned is not None or isinstance(item, AffineFit):
                    changed = True
                    _named(result.written, item.id)
            if changed:
                job.commit()
            self._write_fields(asked, warps, result)
            if any(not isinstance(asked[at], FieldFit) for at in open_rows) or tilt is not None:
                cleared = job.clear_stale_deformations()
                if cleared:
                    result.details["deformation_cleared"] = cleared
        return result

    def _write_fields(
        self, asked: list[Registration], warps: list[tuple[int, MappedWarp]], result: WriteResult
    ) -> None:
        """Write the built *warps* (by their place in *asked*) in one go, each on its row."""
        from langslice.job.changing.warps import apply_warps

        answers = apply_warps(self._run.job, [warp for _at, warp in warps])
        for (at, _warp), answer in zip(warps, answers, strict=True):
            if isinstance(answer, RefusedError):
                result.rows[at] = answer.payload(section_id=asked[at].id)
                continue
            result.rows[at] |= {"status": "ok"}
            flagged = flag_words(answer)
            if flagged:
                result.rows[at]["flagged"] = flagged
            _named(result.written, asked[at].id)


def _built(
    fields: list[int], asked: list[Registration], rows: list[Row]
) -> list[tuple[int, MappedWarp]]:
    """The records of the fields at *fields*, built on threads; a field that cannot be built
    gets its refusal on its row."""

    def built(at: int) -> MappedWarp | RefusedError:
        held = asked[at]
        assert isinstance(held, FieldFit)
        try:
            return held.warp
        except RefusedError as refusal:
            return refusal

    at_once = min(len(fields), io_threads())
    if at_once <= 1:
        made = [built(at) for at in fields]
    else:
        with ThreadPoolExecutor(at_once, thread_name_prefix="build-warp") as pool:
            made = list(pool.map(built, fields))
    ready: list[tuple[int, MappedWarp]] = []
    for at, warp in zip(fields, made, strict=True):
        if isinstance(warp, RefusedError):
            rows[at] = warp.payload(section_id=asked[at].id)
        else:
            ready.append((at, warp))
    return ready


def _named(written: list[str], name: str) -> None:
    if name not in written:
        written.append(name)


def _moves(asked: list[Registration], open_rows: list[int]) -> dict[str, float]:
    """The position each section moves to: its moves', else a candidate plane's."""
    moved: dict[str, float] = {}
    for at in open_rows:
        item = asked[at]
        if isinstance(item, Move):
            moved[item.id] = item.position_mm
    for at in open_rows:
        item = asked[at]
        if item.position_mm is not None and item.id not in moved:
            moved[item.id] = item.position_mm
    return moved


def _failed_alone(given: object, asked: Sequence[Registration]) -> list[Failed]:
    """The first failed candidate of each section of *given* (an engine's batch) that has no
    registration among *asked*."""
    if not isinstance(given, Registrations):
        return []
    named = {item.id for item in asked}
    alone: dict[str, Failed] = {}
    for failure in given.failed:
        if failure.section not in named:
            alone.setdefault(failure.section, failure)
    return list(alone.values())


def _angles_differ(registration: Registration, tilt: tuple[float, float] | None) -> bool:
    if registration.angles is None or tilt is None:
        return False
    return not bool(np.allclose(registration.angles, tilt, atol=1e-6))


def _new_angles(
    registration: Registration, held: tuple[float, float]
) -> tuple[float, float] | None:
    """The angles *registration* gives its section: its candidate angles, if not *held*."""
    if registration.angles is None or np.allclose(registration.angles, held, atol=1e-6):
        return None
    return float(registration.angles[0]), float(registration.angles[1])


def _angles_refusal(registration: Registration) -> RefusedError:
    pitch, yaw = registration.angles or (0.0, 0.0)
    return RefusedError(
        f"{registration.id}'s registration was made at pitch {pitch:g}, yaw {yaw:g}, not at the "
        "angles this write gives every section: write it in a call without angles=, "
        "where its section takes its own angles",
    )


def _properties(given: Sequence[Registration], tilt: tuple[float, float] | None) -> list[str]:
    return [
        name
        for name, used in (
            ("position", any(p.position_mm is not None for p in given)),
            ("angles", tilt is not None or any(p.angles is not None for p in given)),
            ("affine", any(isinstance(p, AffineFit) for p in given)),
            ("deformation", any(isinstance(p, FieldFit) for p in given)),
        )
        if used
    ]
