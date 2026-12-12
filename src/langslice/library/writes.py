"""The writes of a plugin context (``ctx.writes``): each one undo step through the
tools' operations.

:class:`Writes` writes proposals (positions, transforms, deformations), the
stack's cutting angles, damage marks, made images and layers through the
operations the native tools use, refusing a frozen property (``FROZEN``) and
a proposal whose section changed since its digest (``STALE_INPUT``), and
returns a :class:`WriteResult`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np

from langslice.core.jsonable import to_jsonable
from langslice.core.plugins import Layer
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.stack.part import Written
from langslice.library.history import Registration
from langslice.library.proposal import Proposal, is_stale
from langslice.library.section import LayerRef, Reach, unorient_raster
from langslice.tools.refusal import refused_row, section_refusal, unknown_sections
from langslice.tools.stale import stale_refusal

if TYPE_CHECKING:
    from langslice.tools.changing.warps import MappedWarp, WarpApplied


@dataclass
class WriteResult:
    """What a write did. ``accepted`` is False when the call was refused
    whole (``error`` is the code, ``message`` the words; nothing was
    written); otherwise ``rows`` has one row per proposal (or section) asked,
    in the order given, ``status`` ``ok`` or ``error`` with the code
    (``FROZEN``, ``STALE_INPUT``, ``NOT_FOUND``, ...), and ``written`` the ids
    written (one undo step). :attr:`ok` is True only when every row was
    written; :meth:`failed` lists the rows that were not."""

    accepted: bool = True
    error: str | None = None
    message: str = ""
    written: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether the call was accepted and every row written."""
        return self.accepted and all(row.get("status") == "ok" for row in self.rows)

    def failed(self) -> list[dict[str, Any]]:
        """The rows that were not written (all of them, as one row, when the
        call was refused whole)."""
        if not self.accepted:
            return [{"status": "error", "error": self.error, "message": self.message}]
        return [row for row in self.rows if row.get("status") != "ok"]

    @classmethod
    def refused(cls, refusal: Refused) -> WriteResult:
        return cls(
            accepted=False,
            error=refusal.code,
            message=str(refusal),
            details={key: value for key, value in refusal.facts.items() if key != "message"},
        )

    def refusal(self, section: str) -> Refused:
        """Return why *section* was not written, as the error to raise.

        Parameters
        ----------
        section
            The filename of a section the write was asked for.

        Returns
        -------
        Refused
            The code and words of that section's row, or of the whole
            call when it was refused whole; ``PRECONDITION`` when neither
            names a reason.
        """
        code: object = self.error or RefusalCode.PRECONDITION
        words: object = self.message
        rows = cast("list[dict[str, object]]", self.rows)
        for row in rows:
            if row.get("id") == section and "error" in row:
                code, words = row["error"], row.get("message", "")
        return Refused(str(code), str(words))

    def reply(self) -> dict[str, Any]:
        """The result as reply fields: ``written`` and ``rows``, or the refusal."""
        if not self.accepted:
            return Refused(str(self.error), message=self.message, **self.details).payload()
        return {"written": list(self.written), "rows": [dict(row) for row in self.rows]}


class Writes:
    """Write proposals, damage marks, made images and layers, each one undo
    step: ``ctx.writes``.

    Parameters
    ----------
    reach
        How the context reaches its job: the run, the records and the call,
        which holds who it works for and its write bookkeeping.
    """

    def __init__(self, reach: Reach) -> None:
        self._reach = reach
        self._run = reach.run
        self._call = reach.call
        self._caller = reach.call.caller
        self._records = reach.records

    def add_image(self, section: object, name: str, array: Any, note: str = "") -> dict[str, Any]:
        """Register *array* as the section's made image *name*, made by this
        script (*note* says how; it is recorded as the image's source): a
        ``(H, W)`` array on the section's working grid in the image FILE's
        orientation, before the section's quarter turn and flip, as
        ``ctx.section(...).raster(name, oriented=False)`` and
        ``ctx.section(...).raster(raw=True, oriented=False)`` give the section
        (never an oriented ``raster()``, whose pixels are turned and flipped as
        the section is: a flipped section's oriented raster handed back here
        would be a mirror image); ``uint8``, or floats from 0 to 1. Saved as
        ``sections/<stem>/images/<name>.png``, one undo step; every fit and
        ``look`` can then read it by name. Returns its entry (``source``,
        ``file``, ``digest``). ``Refused`` ``BAD_ARGUMENT`` for a raw channel's
        name, another shape or values."""
        from langslice.tools.changing import images as ops_images

        self._require()
        record = self._records.get(section)
        with self.writing():
            live = self._run.state.by_id(record.id) or record
            given = cast("object", array)
            return ops_images.add_image(
                self._run.job, self._run.workspace, live, str(name), given, note
            )

    def _require(self, *properties: str) -> None:
        caller = self._caller
        if caller.kind != "write":
            raise Refused(
                RefusalCode.INTERNAL,
                f"{caller.name} is declared a read tool and writes nothing; declare kind='write'",
            )
        outside = [name for name in properties if name not in caller.writes]
        if outside:
            raise Refused(
                RefusalCode.INTERNAL,
                f"{caller.name} writes {outside} but declares writes={list(caller.writes)}",
            )

    @contextlib.contextmanager
    def writing(self) -> Iterator[Self]:
        """Hold the job's write lock around several writes: everything
        written inside is ONE undo step. A plugin call's writes are one step
        too, unless another write landed on the job between two of the
        call's (then they stay separate steps, so undo never takes back
        someone else's write); a script's outermost writes are a step each.
        A long tool computes first and applies inside: a proposal whose
        section changed since its digest is refused."""
        job = self._run.job
        call = self._call
        outer = call.depth == 0
        if outer:
            call.begin()
        try:
            with job.writing():
                mark = job.undo.pushed
                if outer and call.step is not None and self._caller.merge_calls:
                    start, pushed, top = call.step
                    if (
                        job.undo.pushed == pushed
                        and job.undo.steps
                        and job.undo.steps[-1].step == top
                    ):
                        mark = start
                call.depth += 1
                try:
                    yield self
                finally:
                    call.depth -= 1
                    job.undo.merge(mark)
                    if outer and job.undo.pushed > mark and job.undo.steps:
                        call.step = (mark, job.undo.pushed, job.undo.steps[-1].step)
        finally:
            if outer:
                call.settle()

    def _logged(
        self,
        properties: Sequence[str],
        run: Callable[[], WriteResult],
        notes: Callable[[WriteResult], dict[str, str]] | None = None,
    ) -> WriteResult:
        """Run one write; a script's write that landed is a ``script_write``
        event of the job's log."""
        if not self._caller.is_script:
            return run()
        outer = self._call.depth == 0
        self._call.begin()
        try:
            result = run()
        finally:
            if outer:
                self._call.settle()
        if result.accepted and result.written:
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
        """Outside a tool call (a script), the deformations a placement write
        made stale, dropped in its undo step (inside one the tool door does
        it after the call)."""
        if self._caller.in_tool_call:
            return []
        return self._run.job.clear_stale_deformations()

    def write(
        self,
        proposals: Sequence[Proposal | Registration],
        *,
        angles: Sequence[float] | None = None,
    ) -> WriteResult:
        """Write *proposals* as one undo step: ``job.write``.

        An entry of ``section.history`` (:class:`Registration`) puts that
        registration back: orientation, transform and deformation together.

        Each proposal is one section's position, in-plane transform or
        deformation (a section makes them: ``placed_at``, ``transform_from``,
        ``deformation_from``, ``fit``). The positions are written first
        (clamped into the atlas range and reported; the stack then runs in the
        order of the positions), then the transforms, then the deformations
        (each replaces the section's deformation, or, made on top of it with
        ``start="current"``, keeps its steps before its own; a later change to
        the section's placement clears it). *angles* ``(pitch_deg, yaw_deg)``
        sets the stack's cutting angles with them, one plane for every
        section: alone, or with every section's position.

        The call is refused whole (``BAD_ARGUMENT``) for a proposal made on
        another job's section: a filename names a section within one job.

        A proposal made or drawn at a candidate plane (``proposal.at``, an
        engine's candidate, a deformation made at a position) writes that
        plane too: its position, unless the call holds a position for that
        section already, and its cutting angles for that section alone, so
        what is written is what its picture showed. Sections may hold angles
        of their own (a brain cut in two blocks); *angles* sets one plane for
        every section instead, and a proposal made at other angles than those
        is refused on its row (``PRECONDITION``).

        The answer has one row per proposal, in the order given: ``ok``, or
        why that proposal was not written while the others were:
        ``STALE_INPUT`` (the section changed since the proposal's digest: its
        placement, images, damage marks or deformation), ``FROZEN`` (the job
        freezes that property, or the transform would turn over a section
        whose orientation is frozen), ``NOT_FOUND``, ``PRECONDITION``. A
        deformation's row carries the numbers of ``Proposal.summary``. The
        call is refused whole, nothing written, for angles the job freezes or
        given with the positions of only some sections. A tool needs
        ``position``, ``affine``, ``deformation`` and ``angles`` in its
        ``writes`` for the parts it writes."""
        asked = list(proposals)
        here = Path(self._run.job.layout.folder).resolve()
        foreign = sorted(
            {
                item.id
                for item in asked
                if isinstance(item, Proposal)
                and Path(item.reach.run.job.layout.folder).resolve() != here
            }
        )
        if foreign:
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                f"proposals of another job's sections ({', '.join(foreign)}): "
                "write each with its own job's write",
            )
        job = self._run.job
        asked = _with_planes(
            asked,
            _tilt(angles),
            lambda name: section_refusal(job, name, "angles") is not None,
        )
        entries = [at for at, item in enumerate(asked) if isinstance(item, Registration)]
        if entries:
            return self._logged(
                ["affine", "deformation"],
                lambda: self._with_history(asked, entries, angles),
            )
        given = [item for item in asked if isinstance(item, Proposal)]
        tilt = _tilt(angles)
        properties = _properties(given, tilt)
        return self._logged(
            properties,
            lambda: self._write(given, tilt, properties),
            lambda result: {p.id: p.note for p in given if p.note and p.id in result.written},
        )

    def _with_history(
        self,
        asked: list[Proposal | Registration],
        entries: list[int],
        angles: Sequence[float] | None,
    ) -> WriteResult:
        """Write history entries and proposals together, one undo step."""
        from langslice.library.history import written_back

        self._require("affine", "deformation")
        backs = [item for item in asked if isinstance(item, Registration)]
        rest = [item for item in asked if isinstance(item, Proposal)]
        with self.writing():
            self._require(*_properties(rest, _tilt(angles)))
            refusal = self._placement_refusal(
                rest, _tilt(angles), {item.id for item in backs if not item.held}
            )
            if refusal is not None:
                return WriteResult.refused(refusal)
            back_rows = written_back(self._run.job, backs)
            result = self.write(rest, angles=angles) if rest or angles is not None else None
        if result is not None and not result.accepted:
            return result
        rows: list[dict[str, Any]] = []
        back_iter, rest_iter = iter(back_rows), iter(result.rows if result else [])
        for at in range(len(asked)):
            rows.append(next(back_iter) if at in entries else next(rest_iter))
        written = [str(row["id"]) for row in back_rows if row.get("status") == "ok"]
        for name in result.written if result else []:
            if name not in written:
                written.append(name)
        return WriteResult(written=written, rows=rows, details=result.details if result else {})

    def _open_rows(
        self,
        proposals: list[Proposal],
        rows: list[dict[str, Any]],
        angles: tuple[float, float] | None = None,
    ) -> tuple[list[int], list[int]]:
        """The proposals a write takes up, and of those the ones that place
        their section; each one it leaves gets its refusal in *rows*. Call it
        inside the write lock."""
        job, state = self._run.job, self._run.state
        open_rows: list[int] = []
        for at, proposal in enumerate(proposals):
            if state.by_id(proposal.id) is None:
                rows[at] = unknown_sections(state, [proposal.id]).payload(section_id=proposal.id)
            elif is_stale(self._reach, proposal):
                rows[at] = stale_refusal().payload(section_id=proposal.id)
            elif _angles_differ(proposal, angles):
                rows[at] = _angles_refusal(proposal).payload(section_id=proposal.id)
            else:
                open_rows.append(at)
        placed: list[int] = []
        for at in open_rows:
            if proposals[at].position_mm is None:
                continue
            frozen = section_refusal(job, proposals[at].id, "position")
            if frozen is None:
                placed.append(at)
            else:
                rows[at] = frozen.payload(section_id=proposals[at].id)
        return open_rows, placed

    def _placement_refusal(
        self,
        proposals: list[Proposal],
        angles: tuple[float, float] | None,
        restored: set[str],
    ) -> Refused | None:
        """The whole-call refusal the placement part of a write would meet
        once the sections in *restored* are put back (their proposals are
        stale by then), or None."""
        from langslice.tools.changing import positions

        _, placed = self._open_rows(proposals, [{"id": p.id} for p in proposals], angles)
        todo = [
            {"id": proposals[at].id, "position_mm": proposals[at].position_mm}
            for at in placed
            if proposals[at].id not in restored
        ]
        if not todo and angles is None:
            return None
        tilt = None if angles is None else {"pitch_deg": angles[0], "yaw_deg": angles[1]}
        try:
            positions.checked_request(self._run.job, todo, tilt)
        except Refused as refusal:
            return refusal
        return None

    def _write(
        self,
        proposals: list[Proposal],
        angles: tuple[float, float] | None,
        properties: Sequence[str],
    ) -> WriteResult:
        from langslice.tools.changing import positions, transforms, warps

        self._require(*properties)
        job, workspace = self._run.job, self._run.workspace
        rows: list[dict[str, Any]] = [{"id": p.id} for p in proposals]
        written: list[str] = []
        reply = WriteResult(written=written, rows=rows)
        with self.writing():
            open_rows, placed = self._open_rows(proposals, rows, angles)
            if placed or angles is not None:
                todo = [
                    {"id": proposals[at].id, "position_mm": proposals[at].position_mm}
                    for at in placed
                ]
                tilt = None if angles is None else {"pitch_deg": angles[0], "yaw_deg": angles[1]}
                try:
                    done = positions.position_sections(job, workspace, todo, tilt)
                except Refused as refusal:
                    return WriteResult.refused(refusal)
                moved = dict(done.written)
                clamped = {name: (asked, used) for name, asked, used in done.clamped}
                for at in placed:
                    name = proposals[at].id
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
                    reply.details["angles"] = [
                        done.cutting_angles["pitch"],
                        done.cutting_angles["yaw"],
                    ]
            if angles is None:
                for at in open_rows:
                    turned = _new_angles(proposals[at])
                    if turned is None or "error" in rows[at]:
                        continue
                    name = proposals[at].id
                    frozen = section_refusal(job, name, "angles")
                    if frozen is not None:
                        rows[at] = frozen.payload(section_id=name)
                        continue
                    record = job.state.by_id(name)
                    assert record is not None
                    record.angles = turned
                    workspace.render_cache.clear()
                    written += [name] if name not in written else []
                    rows[at] = {**rows[at], "id": name, "status": "ok", "angles": list(turned)}
            for at in open_rows:
                stored = proposals[at].stored.transform
                if stored is None or "error" in rows[at]:
                    continue
                name = proposals[at].id
                try:
                    done_ids = transforms.set_transforms(job, {name: stored})
                except Refused as refusal:
                    rows[at] = refusal.payload(section_id=name)
                    rows[at].pop("ids", None)
                    continue
                written += [held for held in done_ids if held not in written]
                rows[at] = {**rows[at], "id": name, "status": "ok"}
            bent = [
                at
                for at in open_rows
                if proposals[at].stored.warp is not None and "error" not in rows[at]
            ]
            applied = warps.apply_warps(job, [_warp_of(proposals[at]) for at in bent])
            for at, row in zip(bent, applied.rows, strict=True):
                rows[at] = {**rows[at], **_warp_row(row)} if row.refusal is None else _warp_row(row)
            written += [name for name in applied.written if name not in written]
            cleared = self._cleared() if properties != ["deformation"] else []
        if cleared:
            reply.details["deformation_cleared"] = cleared
        return reply

    def mark_damage(self, rows: Sequence[Mapping[str, Any]]) -> WriteResult:
        """Mark atlas regions a section has lost (``rows``: ``{"id", "regions",
        "note"?}``; empty regions clear the marks), as ``mark_damage`` does."""
        return self._logged(
            ["damage"],
            lambda: self._mark_damage(rows),
            lambda result: {
                str(row.get("id")): str(row.get("note"))
                for row in rows
                if row.get("note") and str(row.get("id")) in result.written
            },
        )

    def _mark_damage(self, rows: Sequence[Mapping[str, Any]]) -> WriteResult:
        from langslice.tools.changing import damage

        self._require()
        job, workspace = self._run.job, self._run.workspace
        with self.writing():
            state = self._run.state
            out: list[dict[str, Any]] = []
            written: list[str] = []
            for row in rows:
                record = state.resolve(row.get("id"))
                if record is None:
                    ref = str(row.get("id"))
                    out.append(unknown_sections(state, [ref]).payload(section_id=ref))
                    continue
                name = record.id
                try:
                    done = damage.mark_damage(
                        job,
                        workspace,
                        name,
                        list(row.get("regions") or ()),
                        str(row.get("note") or ""),
                    )
                except Refused as refusal:
                    out.append(refusal.payload(section_id=name))
                    continue
                out.append(
                    {
                        "id": name,
                        "status": "ok",
                        "regions": list(done.regions),
                        "written": done.written,
                    }
                )
                if done.written:
                    written.append(name)
        return WriteResult(written=written, rows=out)

    def add_layer(self, section: object, layer: Layer) -> LayerRef:
        """Leave *layer* on the section so ``look`` can draw it (``layers=``)
        and ``status`` lists it. The layer's file goes under this tool's
        folder (a script's under ``plugins/script/``); the reference joins
        the section's state, so undoing the call (a script's: the write)
        that made it hides it. A layer of the same name on the section
        replaces the earlier one. Only a ``write`` tool leaves layers."""
        outer = self._call.depth == 0
        self._call.begin()
        try:
            ref = self._add_layer(section, layer)
        finally:
            if outer:
                self._call.settle()
        if self._caller.is_script:
            self._script_event(property=["layer"], sections=[ref.section], notes={}, layer=ref.name)
        return ref

    def _add_layer(self, section: object, layer: Layer) -> LayerRef:
        from langslice.job.plugin_store import register_layer

        self._require()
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
            before = job.snapshot()
            ref = register_layer(
                job.layout, record, self._caller.name, self._call.id, layer, persist=job.persist
            )
            job.commit(before)
        return LayerRef(
            id=ref["id"],
            section=record.id,
            name=ref["name"],
            kind=ref["kind"],
            frame=ref["frame"],
            file=ref["file"],
        )


def _warp_row(applied: WarpApplied) -> Written:
    """Return one warp's row: its refusal, or ``ok`` with its numbers."""
    if applied.refusal is not None:
        return refused_row(applied.id, applied.refusal)
    row: Written = {"id": applied.id, "status": "ok"}
    row.update(to_jsonable(applied.numbers or {}))
    return row


def _warp_of(proposal: Proposal) -> MappedWarp:
    """Return the deformation *proposal* holds."""
    warp = proposal.stored.warp
    assert warp is not None
    return warp


def _with_planes(
    asked: list[Proposal | Registration],
    tilt: tuple[float, float] | None,
    frozen_angles: Callable[[str], bool],
) -> list[Proposal | Registration]:
    """*asked* with the position of each proposal made at a candidate plane
    written before it, when no other proposal in *asked* places that section
    and its candidate angles do not conflict with *tilt*
    (:func:`_angles_differ`) nor are frozen (*frozen_angles* of its id) when
    they are new: such a proposal is refused on its row, its section left
    where it is."""
    placed = {
        item.id for item in asked if isinstance(item, Proposal) and item.position_mm is not None
    }
    out: list[Proposal | Registration] = []
    for item in asked:
        if (
            isinstance(item, Proposal)
            and item.at_position_mm is not None
            and item.position_mm is None
            and item.id not in placed
            and not _angles_differ(item, tilt)
            and not (_new_angles(item) is not None and tilt is None and frozen_angles(item.id))
        ):
            out.append(replace(item.section.placed_at(item.at_position_mm), digest=item.digest))
            placed.add(item.id)
        out.append(item)
    return out


def _angles_differ(proposal: Proposal, tilt: tuple[float, float] | None) -> bool:
    """Whether *proposal* was made at candidate angles other than *tilt*, the
    one plane the same write gives every section (never with no *tilt*: the
    proposal's section takes its own angles then)."""
    if proposal.at_angles is None or tilt is None:
        return False
    return not bool(np.allclose(proposal.at_angles, tilt, atol=1e-6))


def _new_angles(proposal: Proposal) -> tuple[float, float] | None:
    """The angles *proposal* gives its section: its candidate angles when they
    are not the section's own; None otherwise."""
    if proposal.at_angles is None:
        return None
    held = proposal.section.angles
    if np.allclose(proposal.at_angles, held, atol=1e-6):
        return None
    return float(proposal.at_angles[0]), float(proposal.at_angles[1])


def _angles_refusal(proposal: Proposal) -> Refused:
    pitch, yaw = proposal.at_angles or (0.0, 0.0)
    return Refused(
        RefusalCode.PRECONDITION,
        f"{proposal.id}'s proposal was made at pitch {pitch:g}, yaw {yaw:g}, not at the "
        "angles this write gives every section: write it in a call without angles=, "
        "where its section takes its own angles",
    )


def _tilt(angles: Sequence[float] | None) -> tuple[float, float] | None:
    """``(pitch_deg, yaw_deg)`` as floats, or None."""
    return None if angles is None else (float(angles[0]), float(angles[1]))


def _properties(given: Sequence[Proposal], tilt: tuple[float, float] | None) -> list[str]:
    """The properties writing *given* (and *tilt*) changes."""
    return [
        name
        for name, used in (
            ("position", any(p.position_mm is not None for p in given)),
            ("angles", tilt is not None or any(_new_angles(p) is not None for p in given)),
            ("affine", any(p.stored.transform is not None for p in given)),
            ("deformation", any(p.stored.warp is not None for p in given)),
        )
        if used
    ]
