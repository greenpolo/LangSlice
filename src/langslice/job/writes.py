"""A script's writes (``job.write``, ``job.add_layer``): registrations, the
stack's cutting angles and layers, through the operations the native tools use.
A registration whose section changed since its digest is refused.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np

from langslice.core.pictures.section_layers import Layer
from langslice.core.refusal import FAILED_STATUSES, RefusedError
from langslice.core.stack.deformation import flag_words
from langslice.core.stack.images import LayerRef
from langslice.core.stack.part import Written
from langslice.core.stack.stack import unknown_sections
from langslice.job.caller import SCRIPT_CALLER
from langslice.job.registration import Registration, Registrations, built_warps, is_stale
from langslice.job.section import Reach, unorient_raster
from langslice.job.stale import stale_refusal

WRITE_REPR_REFUSALS = 3
"""How many refused rows a printed :class:`WriteResult` names; ``.reply()`` holds them all."""

if TYPE_CHECKING:
    from langslice.job.changing.warps import WarpApplied
    from langslice.job.registration import Failed


@dataclass
class WriteResult:
    """What a write did: ``rows`` has one row per registration (or section) asked, in the
    order given, ``status`` ``ok`` or ``error`` with its ``message``, and ``written`` the ids
    written (one write). :attr:`ok` is True only when every row
    was written; :meth:`failed` lists the rows that were not. A write refused whole raises
    ``RefusedError`` and writes nothing.
    """

    written: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether every row was written."""
        return all(row.get("status") == "ok" for row in self.rows)

    def failed(self) -> list[dict[str, Any]]:
        """The rows that were not written."""
        return [row for row in self.rows if row.get("status") != "ok"]

    def refusal(self, section: str) -> RefusedError:
        """Why *section* was not written, as the error to raise.

        Its row's words; a refusal that says so when its row names no reason.
        """
        words: object = f"{section} was not written"
        rows = cast("list[dict[str, object]]", self.rows)
        for row in rows:
            if row.get("id") == section and _refused(row):
                words = row.get("message", words)
        return RefusedError(str(words))

    def __repr__(self) -> str:
        """How many were written and not, with the first few refusals; :meth:`reply` gives
        every row."""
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
    """Write registrations and layers, each one write."""

    def __init__(self, reach: Reach) -> None:
        self._reach = reach
        self._run = reach.run
        self._call = reach.call
        self._records = reach.records

    @contextlib.contextmanager
    def writing(self) -> Iterator[Self]:
        """Hold the job's write block around several writes: the state files they change are
        saved once, as the block ends. A long computation runs first and applies inside: a
        registration whose section changed since its digest is refused.
        """
        job = self._run.job
        call = self._call
        outer = call.depth == 0
        if outer:
            call.begin()
        try:
            with job.writing():
                call.depth += 1
                try:
                    yield self
                finally:
                    call.depth -= 1
        finally:
            if outer:
                call.settle()

    def _logged(
        self,
        properties: Sequence[str],
        run: Callable[[], WriteResult],
        notes: Callable[[WriteResult], dict[str, str]] | None = None,
    ) -> WriteResult:
        """Run one write; a script's write that landed is a ``script_write`` log event."""
        outer = self._call.depth == 0
        self._call.begin()
        try:
            result = run()
        finally:
            if outer:
                self._call.settle()
        if result.written:
            self._script_event(
                property=list(properties),
                sections=list(result.written),
                notes=notes(result) if notes is not None else {},
            )
        return result

    def _script_event(self, **fields: Any) -> None:
        import sys

        self._run.job.layout.log_event(
            "script_write",
            **fields,
            argv0=str(sys.argv[0]) if sys.argv else "",
            call=self._call.id,
        )

    def _cleared(self) -> list[str]:
        """The deformations a placement write made stale, dropped in the same write."""
        return self._run.job.clear_stale_deformations()

    def write(
        self,
        registrations: Sequence[Registration],
        *,
        angles: Sequence[float] | None = None,
    ) -> WriteResult:
        """Write *registrations* as one write: ``job.write``.

        Each registration is one section's position, in-plane transform or deformation (a
        section makes them: ``placed_at``, ``transform_from``, ``deformation_from``,
        ``registration_from``). The positions are written first (clamped into the atlas range and
        reported; the stack then runs in the order of the positions), then the transforms,
        then the deformations (each replaces the section's deformation, or, made on top of
        it with ``start="current"``, keeps its steps before its own; a later change to the
        section's placement clears it). *angles* ``(pitch_deg, yaw_deg)`` sets the stack's
        cutting angles with them, one plane for every section: alone, or with every
        section's position.

        A registration made or drawn at a candidate plane (``registration.at``, an engine's
        candidate) writes that plane too: its position, unless the call holds one for that
        section already, and its cutting angles for that section alone, so what is written
        is what its picture showed. Sections may hold angles of their own (a brain cut in
        two blocks); *angles* sets one plane for every section instead, and a registration made
        at other angles than those is refused on its row.

        The answer has one row per registration, in the order given: ``ok``, or why that
        registration was not written while the others were (its section changed since the
        registration's digest, no such section, a section not ready for it). A
        deformation that raised flags says ``flagged`` on its row, its codes in one line
        (their numbers are ``Registration.summary``'s ``flags``). A call refused whole raises
        ``RefusedError``, nothing written: angles given with the positions of only some
        sections, a registration of another job's section, an entry that is
        not a registration.

        A batch an engine returned (:class:`~langslice.job.registration.Registrations`) writes its
        registrations; each section with no registration in it, only failed candidates, gets one row
        after them with its first candidate's refusal, so ``ok`` is False when a fit failed.
        """
        asked = list(registrations)
        _refuse_unwritable(asked)
        unanswered = _failed_alone(registrations, asked)
        result = self._write_asked(asked, angles)
        if not unanswered:
            return result
        rows = [failure.refusal.payload(section_id=failure.section) for failure in unanswered]
        return replace(result, rows=[*result.rows, *rows])

    def _write_asked(
        self,
        asked: list[Registration],
        angles: Sequence[float] | None,
    ) -> WriteResult:
        """:meth:`write` of *asked*, every entry a registration."""
        here = Path(self._run.job.layout.folder).resolve()
        foreign = sorted(
            {item.id for item in asked if Path(item.reach.run.job.layout.folder).resolve() != here}
        )
        if foreign:
            raise RefusedError(
                f"registrations of another job's sections ({', '.join(foreign)}): "
                "write each with its own job's write",
            )
        tilt = _tilt(angles)
        given = _with_planes(asked, tilt)
        properties = _properties(given, tilt)
        return self._logged(
            properties,
            lambda: self._write(given, tilt, properties),
            lambda result: {p.id: p.note for p in given if p.note and p.id in result.written},
        )

    def _open_rows(
        self,
        registrations: list[Registration],
        rows: list[dict[str, Any]],
        angles: tuple[float, float] | None = None,
    ) -> tuple[list[int], list[int]]:
        """The registrations a write takes up, and those that place their section."""
        state = self._run.state
        open_rows: list[int] = []
        for at, registration in enumerate(registrations):
            if state.by_id(registration.id) is None:
                rows[at] = unknown_sections(state, [registration.id]).payload(
                    section_id=registration.id
                )
            elif is_stale(self._reach, registration):
                rows[at] = stale_refusal().payload(section_id=registration.id)
            elif _angles_differ(registration, angles):
                rows[at] = _angles_refusal(registration).payload(section_id=registration.id)
            else:
                open_rows.append(at)
        placed = [at for at in open_rows if registrations[at].position_mm is not None]
        return open_rows, placed

    def _write(
        self,
        registrations: list[Registration],
        angles: tuple[float, float] | None,
        properties: Sequence[str],
    ) -> WriteResult:
        from langslice.job.changing import positions, warps

        job, workspace = self._run.job, self._run.workspace
        rows: list[dict[str, Any]] = [{"id": p.id} for p in registrations]
        written: list[str] = []
        reply = WriteResult(written=written, rows=rows)
        with self.writing():
            open_rows, placed = self._open_rows(registrations, rows, angles)
            if placed or angles is not None:
                todo = [
                    (held.id, float(held.position_mm))
                    for held in (registrations[at] for at in placed)
                    if held.position_mm is not None
                ]
                done = positions.position_sections(job, workspace, todo, angles)
                moved = dict(done.written)
                clamped = {name: (asked, used) for name, asked, used in done.clamped}
                for at in placed:
                    name = registrations[at].id
                    rows[at] = {
                        "id": name,
                        "status": "ok",
                        "position_mm": round(float(moved[name]), 4),
                    }
                    if name in clamped:
                        rows[at]["clamped_from_mm"] = round(float(clamped[name][0]), 4)
                        rows[at]["position_mm"] = round(float(clamped[name][1]), 4)
                written += [name for name in moved if name not in written]
                if done.cutting_angles is not None:
                    reply.details["angles"] = list(done.cutting_angles)
            changed = False
            if angles is None:
                for at in open_rows:
                    turned = _new_angles(registrations[at])
                    if turned is None or _refused(rows[at]):
                        continue
                    name = registrations[at].id
                    record = job.state.by_id(name)
                    assert record is not None
                    record.angles = turned
                    workspace.render_cache.clear()
                    changed = True
                    written += [name] if name not in written else []
                    rows[at] = {**rows[at], "id": name, "status": "ok", "angles": list(turned)}
            for at in open_rows:
                transform = registrations[at].transform
                if transform is None or _refused(rows[at]):
                    continue
                name = registrations[at].id
                record = job.state.by_id(name)
                if record is None:
                    rows[at] = unknown_sections(job.state, [name]).payload(section_id=name)
                    rows[at].pop("ids", None)
                    continue
                record.transform = transform
                changed = True
                written += [name] if name not in written else []
                rows[at] = {**rows[at], "id": name, "status": "ok"}
            if changed:
                job.commit()
            bent = [
                at
                for at in open_rows
                if registrations[at].full_map is not None and not _refused(rows[at])
            ]
            built = built_warps([registrations[at] for at in bent])
            for at, made in zip(bent, built, strict=True):
                if isinstance(made, RefusedError):
                    rows[at] = _refused_row(registrations[at].id, made)
            ready = [
                (at, made)
                for at, made in zip(bent, built, strict=True)
                if not isinstance(made, RefusedError)
            ]
            applied = warps.apply_warps(job, [made for _, made in ready])
            for (at, _), row in zip(ready, applied.rows, strict=True):
                rows[at] = {**rows[at], **_warp_row(row)} if row.refusal is None else _warp_row(row)
            written += [name for name in applied.written if name not in written]
            cleared = self._cleared() if properties != ["deformation"] else []
        if cleared:
            reply.details["deformation_cleared"] = cleared
        return reply

    def add_layer(self, section: object, layer: Layer) -> LayerRef:
        """Leave *layer* on the section so ``look`` can draw it (``layers=``) and ``status``
        lists it. The layer's file goes under the job's ``layers/`` folder; the reference
        joins the section's state, and putting an earlier registration back leaves it. A
        layer of the same name replaces the earlier one.
        """
        outer = self._call.depth == 0
        self._call.begin()
        try:
            ref = self._add_layer(section, layer)
        finally:
            if outer:
                self._call.settle()
        held = self._records.get(section)
        self._script_event(property=["layer"], sections=[held.id], notes={}, layer=ref.name)
        return ref

    def _add_layer(self, section: object, layer: Layer) -> LayerRef:
        from langslice.job.layer_store import register_layer

        layer.check()
        held = self._records.get(section)
        job = self._run.job
        if layer.frame == "oriented":
            layer = replace(
                layer,
                frame="section_px",
                raster=unorient_raster(np.asarray(layer.raster), held.rotation_deg, held.flip),
            )
        with self.writing():
            record = self._run.state.by_id(held.id)
            assert record is not None
            ref = register_layer(
                job.layout, record, SCRIPT_CALLER, self._call.id, layer, persist=job.persist
            )
            job.commit()
        return next(held_ref for held_ref in record.layers if held_ref.id == ref["id"])


def _refused_row(section_id: str, refusal: RefusedError) -> Written:
    """A refused section's row: ``id``, ``status``, ``message`` and the facts."""
    if "id" in refusal.facts:
        return cast("Written", refusal.payload())
    return cast("Written", refusal.payload(section_id=section_id))


def _refused(row: Mapping[str, object]) -> bool:
    """Whether a reply row says its section was refused."""
    return row.get("status") in FAILED_STATUSES


def _warp_row(applied: WarpApplied) -> Written:
    if applied.refusal is not None:
        return _refused_row(applied.id, applied.refusal)
    row: Written = {"id": applied.id, "status": "ok"}
    flagged = "" if applied.numbers is None else flag_words(applied.numbers)
    if flagged:
        row["flagged"] = flagged
    return row


def _refuse_unwritable(asked: Sequence[object]) -> None:
    """Refuse a write holding an entry that is not a registration: such an entry
    would be written as nothing."""
    for at, item in enumerate(asked):
        if not isinstance(item, Registration):
            raise RefusedError(
                f"entry {at} is a {type(item).__name__}, which a write cannot hold: a write takes "
                "registrations (section.placed_at, transform_from, deformation_from, "
                "registration_from, an engine's Registrations); nothing was written",
            )


def _failed_alone(given: object, asked: Sequence[Registration]) -> list[Failed]:
    """The first failed candidate of each section of *given* (a batch an engine returned) that
    has no registration among *asked*."""
    if not isinstance(given, Registrations):
        return []
    named = {item.id for item in asked}
    alone: dict[str, Failed] = {}
    for failure in given.failed:
        if failure.section not in named:
            alone.setdefault(failure.section, failure)
    return list(alone.values())


def _with_planes(
    asked: list[Registration],
    tilt: tuple[float, float] | None,
) -> list[Registration]:
    """*asked* with candidate-plane positions added; conflicting angles refuse that row."""
    placed = {item.id for item in asked if item.position_mm is not None}
    out: list[Registration] = []
    for item in asked:
        if (
            item.at_position_mm is not None
            and item.position_mm is None
            and item.id not in placed
            and not _angles_differ(item, tilt)
        ):
            out.append(replace(item.section.placed_at(item.at_position_mm), digest=item.digest))
            placed.add(item.id)
        out.append(item)
    return out


def _angles_differ(registration: Registration, tilt: tuple[float, float] | None) -> bool:
    """Whether *registration* was made at candidate angles other than *tilt* (never without
    one)."""
    if registration.at_angles is None or tilt is None:
        return False
    return not bool(np.allclose(registration.at_angles, tilt, atol=1e-6))


def _new_angles(registration: Registration) -> tuple[float, float] | None:
    """The angles *registration* gives its section: its candidate angles, if not its own."""
    if registration.at_angles is None:
        return None
    held = registration.section.angles
    if np.allclose(registration.at_angles, held, atol=1e-6):
        return None
    return float(registration.at_angles[0]), float(registration.at_angles[1])


def _angles_refusal(registration: Registration) -> RefusedError:
    pitch, yaw = registration.at_angles or (0.0, 0.0)
    return RefusedError(
        f"{registration.id}'s registration was made at pitch {pitch:g}, yaw {yaw:g}, not at the "
        "angles this write gives every section: write it in a call without angles=, "
        "where its section takes its own angles",
    )


def _tilt(angles: Sequence[float] | None) -> tuple[float, float] | None:
    """``(pitch_deg, yaw_deg)`` as floats, or None."""
    return None if angles is None else (float(angles[0]), float(angles[1]))


def _properties(given: Sequence[Registration], tilt: tuple[float, float] | None) -> list[str]:
    return [
        name
        for name, used in (
            ("position", any(p.position_mm is not None for p in given)),
            ("angles", tilt is not None or any(_new_angles(p) is not None for p in given)),
            ("affine", any(p.transform is not None for p in given)),
            ("deformation", any(p.full_map is not None for p in given)),
        )
        if used
    ]
