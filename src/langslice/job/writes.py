"""A script's writes (``job.write``): registrations and the stack's cutting angles, one write.
A registration whose section changed since its digest is refused on its row."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np

from langslice.core.refusal import RefusedError
from langslice.core.stack import record_store
from langslice.core.stack.deformation import flag_words
from langslice.core.stack.stack import Stack, unknown_sections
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
"""How many refused rows a printed :class:`WriteResult` names."""

Row = dict[str, object]
Tilt = tuple[float, float] | None


@dataclass
class WriteResult:
    """What a write did: ``rows``, one per registration in order (``status`` ``ok``, or an error
    with its ``message``), ``written`` the ids written and ``details`` the stack's ``angles``
    and the deformations cleared."""

    written: list[str] = field(default_factory=list[str])
    rows: list[Row] = field(default_factory=list[Row])
    details: dict[str, object] = field(default_factory=dict[str, object])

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

    def reply(self) -> dict[str, object]:
        """The result as reply fields: ``written`` and ``rows``."""
        return {"written": list(self.written), "rows": [dict(row) for row in self.rows]}


class Writes:
    """Write registrations, each call one write."""

    def __init__(self, reach: Reach) -> None:
        self._run = reach.run

    @contextlib.contextmanager
    def writing(self) -> Generator[Self]:
        """Hold the job's write block around several writes, saved once as it ends."""
        with self._run.job.writing():
            yield self

    def write(
        self, registrations: Sequence[object], *, angles: Sequence[float] | None = None
    ) -> WriteResult:
        """Write *registrations* as one write (``job.write``): positions first (clamped, the
        stack then in their order), then cutting angles (*angles* one plane for every
        section), transforms and deformations; a candidate plane is written with its
        registration. One row per registration, ``ok`` or why not; an engine's batch adds a row
        per section it made nothing for. Refused whole for an entry that is not a registration
        or is another job's."""
        asked: list[Registration] = []
        for at, item in enumerate(registrations):
            if not isinstance(item, REGISTRATIONS):
                raise RefusedError(
                    f"entry {at} is a {type(item).__name__}, which a write cannot hold: a write "
                    "takes registrations (section.placed_at, transform_from, deformation_from, "
                    "an engine's Registrations); nothing was written",
                )
            asked.append(item)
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
        result.written = list(dict.fromkeys(result.written))
        if result.written:
            self._run.job.layout.log(
                ScriptWrite(
                    property=tuple(_properties(asked, tilt)),
                    sections=tuple(result.written),
                    notes={r.id: r.note for r in asked if r.note and r.id in result.written},
                    argv0=str(sys.argv[0]) if sys.argv else "",
                )
            )
        if isinstance(registrations, Registrations):
            named = {item.id for item in asked}
            alone: dict[str, Failed] = {}
            for failure in registrations.failed:
                if failure.section not in named:
                    alone.setdefault(failure.section, failure)
            result.rows += [f.refusal.payload(section_id=f.section) for f in alone.values()]
        return result

    def _write(self, asked: list[Registration], tilt: Tilt) -> WriteResult:
        job = self._run.job
        result = WriteResult(rows=[{"id": item.id} for item in asked])
        rows = result.rows
        with job.writing():
            for at, item in enumerate(asked):
                refusal = _refusal(item, job.state, tilt)
                if refusal is not None:
                    rows[at] = refusal.payload(section_id=item.id)
            open_rows = [at for at, row in enumerate(rows) if "status" not in row]
            fits = [(at, item) for at in open_rows if isinstance(item := asked[at], FieldFit)]
            warps = _built(fits, rows)
            self._place(asked, open_rows, tilt, result)
            changed = False
            for at in open_rows:
                item, record = asked[at], job.state.by_id(asked[at].id)
                if record is None:
                    continue
                turned = None if tilt is not None else _turned(item, record.angles)
                if turned is not None:
                    record.angles = turned
                    self._run.workspace.render_cache.clear()
                    rows[at] |= {"status": "ok", "angles": list(turned)}
                if isinstance(item, AffineFit):
                    record.transform = item.transform
                    rows[at] |= {"status": "ok"}
                if turned is not None or isinstance(item, AffineFit):
                    changed = True
                    result.written.append(item.id)
            if changed:
                job.commit()
            self._warp(warps, rows, result)
            if any(not isinstance(asked[at], FieldFit) for at in open_rows) or tilt is not None:
                cleared = record_store.clear_stale(job.state)
                if cleared:
                    job.commit()
                    result.details["deformation_cleared"] = cleared
        return result

    def _place(
        self, asked: list[Registration], open_rows: list[int], tilt: Tilt, result: WriteResult
    ) -> None:
        """Write the positions that moves, then candidate planes, give, and *tilt*."""
        from langslice.job.changing import positions

        moved = {
            item.id: item.position_mm for at in open_rows if isinstance(item := asked[at], Move)
        }
        for at in open_rows:
            if (mm := asked[at].position_mm) is not None:
                moved.setdefault(asked[at].id, mm)
        if not moved and tilt is None:
            return
        run = self._run
        done = positions.position_sections(run.job, run.workspace, list(moved.items()), tilt)
        clamped = {name: asked_mm for name, asked_mm, _used in done.clamped}
        used = dict(done.written)
        for at in open_rows:
            name = asked[at].id
            if name in used and asked[at].position_mm is not None:
                result.rows[at] |= {"status": "ok", "position_mm": round(float(used[name]), 4)}
                if name in clamped:
                    result.rows[at]["clamped_from_mm"] = round(float(clamped[name]), 4)
        result.written += list(used)
        if done.cutting_angles is not None:
            result.details["angles"] = list(done.cutting_angles)

    def _warp(
        self, warps: list[tuple[int, MappedWarp]], rows: list[Row], result: WriteResult
    ) -> None:
        """Write the built *warps* in one go, each on its row."""
        from langslice.job.changing.warps import apply_warps

        answers = apply_warps(self._run.job, [warp for _at, warp in warps])
        for (at, warp), answer in zip(warps, answers, strict=True):
            if isinstance(answer, RefusedError):
                rows[at] = answer.payload(section_id=warp.id)
                continue
            rows[at] |= {"status": "ok"}
            flagged = flag_words(answer)
            if flagged:
                rows[at]["flagged"] = flagged
            result.written.append(warp.id)


def _refusal(item: Registration, state: Stack, tilt: Tilt) -> RefusedError | None:
    """Why *item* cannot be written now: an unknown or changed section, or angles other than
    the ones this write gives every section."""
    if state.by_id(item.id) is None:
        return unknown_sections(state, [item.id])
    if not is_current(item, state):
        return stale_refusal()
    if item.angles is None or tilt is None or np.allclose(item.angles, tilt, atol=1e-6):
        return None
    pitch, yaw = item.angles
    return RefusedError(
        f"{item.id}'s registration was made at pitch {pitch:g}, yaw {yaw:g}, not at the "
        "angles this write gives every section: write it in a call without angles=, "
        "where its section takes its own angles",
    )


def _built(fits: list[tuple[int, FieldFit]], rows: list[Row]) -> list[tuple[int, MappedWarp]]:
    """The records of *fits*, built on threads; a refusal goes on its row."""

    def built(fit: FieldFit) -> MappedWarp | RefusedError:
        try:
            return fit.warp
        except RefusedError as refusal:
            return refusal

    at_once = min(len(fits), io_threads())
    if at_once <= 1:
        made = [built(fit) for _at, fit in fits]
    else:
        with ThreadPoolExecutor(at_once, thread_name_prefix="build-warp") as pool:
            made = list(pool.map(built, [fit for _at, fit in fits]))
    ready: list[tuple[int, MappedWarp]] = []
    for (at, fit), warp in zip(fits, made, strict=True):
        if isinstance(warp, RefusedError):
            rows[at] = warp.payload(section_id=fit.id)
        else:
            ready.append((at, warp))
    return ready


def _turned(item: Registration, held: tuple[float, float]) -> tuple[float, float] | None:
    """The angles *item* gives its section: its candidate angles, if not *held*."""
    if item.angles is None or np.allclose(item.angles, held, atol=1e-6):
        return None
    return float(item.angles[0]), float(item.angles[1])


def _properties(given: Sequence[Registration], tilt: Tilt) -> list[str]:
    used = {
        "position": any(p.position_mm is not None for p in given),
        "angles": tilt is not None or any(p.angles is not None for p in given),
        "affine": any(isinstance(p, AffineFit) for p in given),
        "deformation": any(isinstance(p, FieldFit) for p in given),
    }
    return [name for name, held in used.items() if held]
