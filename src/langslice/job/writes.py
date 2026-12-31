"""The writes of a script's context (``ctx.writes``): registrations, the stack's cutting
angles, damage marks, made images and layers, through the operations the native
tools use. A registration whose section changed since its digest is refused
(``STALE_INPUT``).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np

from langslice.core.jsonable import to_jsonable
from langslice.core.pictures.section_layers import Layer
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.images import LayerRef
from langslice.core.stack.part import Written
from langslice.job.caller import SCRIPT_CALLER
from langslice.job.history import Registration as HistoryEntry
from langslice.job.refusal import refused_row, unknown_sections
from langslice.job.registration import Registration, Registrations, built_warps, is_stale
from langslice.job.section import Reach, unorient_raster
from langslice.job.stale import stale_refusal

LUMINANCE = np.array([0.299, 0.587, 0.114])
"""ITU-R 601-2 luma weights of R, G and B, as PIL's ``convert("L")`` reads an RGB picture: an
RGB image handed to :meth:`Writes.add_image` becomes these grey levels."""

if TYPE_CHECKING:
    from langslice.core.geometry.image import Image
    from langslice.core.stack.section import SectionRecord
    from langslice.job.changing.warps import WarpApplied
    from langslice.job.registration import Failed


@dataclass
class WriteResult:
    """What a write did.

    ``accepted`` is False when the call was refused whole (``error`` is the code,
    ``message`` the words; nothing was written); otherwise ``rows`` has one row per
    registration (or section) asked, in the order given, ``status`` ``ok`` or ``error``
    with the code (``STALE_INPUT``, ``NOT_FOUND``, ...), and ``written`` the ids
    written (one write). :attr:`ok` is True only when every row was written;
    :meth:`failed` lists the rows that were not.
    """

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
        """The rows that were not written (all, as one row, when the call was refused whole)."""
        if not self.accepted:
            return [{"status": "error", "error": self.error, "message": self.message}]
        return [row for row in self.rows if row.get("status") != "ok"]

    @classmethod
    def refused(cls, refusal: RefusedError) -> WriteResult:
        return cls(
            accepted=False,
            error=refusal.code,
            message=str(refusal),
            details={key: value for key, value in refusal.facts.items() if key != "message"},
        )

    def refusal(self, section: str) -> RefusedError:
        """Why *section* was not written, as the error to raise.

        Its row's code and words, or the whole call's when it was refused whole;
        ``PRECONDITION`` when neither names a reason.
        """
        code: object = self.error or RefusalCode.PRECONDITION
        words: object = self.message
        rows = cast("list[dict[str, object]]", self.rows)
        for row in rows:
            if row.get("id") == section and "error" in row:
                code, words = row["error"], row.get("message", "")
        return RefusedError(str(code), str(words))

    def reply(self) -> dict[str, Any]:
        """The result as reply fields: ``written`` and ``rows``, or the refusal."""
        if not self.accepted:
            return RefusedError(str(self.error), message=self.message, **self.details).payload()
        return {"written": list(self.written), "rows": [dict(row) for row in self.rows]}


class Writes:
    """Write registrations, damage marks, made images and layers, each one write: ``ctx.writes``."""

    def __init__(self, reach: Reach) -> None:
        self._reach = reach
        self._run = reach.run
        self._call = reach.call
        self._records = reach.records

    def add_image(self, section: object, name: str, array: Any, note: str = "") -> dict[str, Any]:
        """Register *array* as the section's made image *name*, made by this script (*note*
        says how; it is recorded as the image's source).

        *array* is an :class:`~langslice.core.geometry.image.Image` of the section's
        (``section.image(...)``, ``section.raster(...)``, or one of your own placed in the
        section's millimetres) with grey levels 0..255, or RGB (read as luminance): it is
        read onto the section's working grid, the edge pixel carried past its edge. Or a
        ``(H, W)`` array on that working grid in the image FILE's orientation, before the
        section's quarter turn and flip, as ``ctx.section(...).raster(name, oriented=False)``
        gives it (never an oriented ``raster()``'s array: a flipped section's oriented
        pixels handed back here would be a mirror image): ``uint8``, or floats from 0 to 1.
        Saved as ``sections/<stem>/images/<name>.png``, one write; every fit and ``look``
        can then read it by name. Returns its entry (``source``, ``file``, ``digest``).
        ``RefusedError`` ``BAD_ARGUMENT`` for a raw channel's name, another shape or
        values (floats past 0..1 in an array: divide by 255, or pass the ``Image``).
        """
        from langslice.core.geometry.image import Image
        from langslice.job.changing import images as ops_images

        record = self._records.get(section)
        given: object = array
        if isinstance(array, Image):
            given = self._working_grey(record, array)
        with self.writing():
            live = self._run.state.by_id(record.id) or record
            return ops_images.add_image(
                self._run.job, self._run.workspace, live, str(name), given, note
            )

    def _working_grey(self, record: SectionRecord, image: Image) -> np.ndarray:
        """*image*'s grey levels read at every pixel of *record*'s working grid, ``uint8``."""
        from langslice.core.geometry.coordinate_space import CoordinateSpace
        from langslice.job.section import section_of

        pixels = np.asarray(image.array)
        if image.dimension != 2 or pixels.ndim not in (2, 3):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"an image to add is 2-D, grey or RGB; got an Image of shape {pixels.shape}",
            )
        if np.shape(image.affine) != (3, 3):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "an Image to add is placed in the section's millimetres, as section.image() "
                "is; this one is placed in a 3-D space (an atlas reslice?). Resample it onto "
                "section.image()'s grid first.",
            )
        grey = image if pixels.ndim == 2 else image.with_array(pixels[..., :3] @ LUMINANCE)
        (width, height), _factor = self._run.workspace.working_size(record.id)
        y, x = np.mgrid[0:height, 0:width].astype(np.float64)
        index = section_of(self._reach, record).transform_points(
            np.stack([x, y], axis=-1), src=CoordinateSpace.WORKING, dst=grey
        )
        levels = grey.values(index, order=1, fill=None)
        return np.rint(np.clip(levels, 0.0, 255.0)).astype(np.uint8)

    @contextlib.contextmanager
    def writing(self) -> Iterator[Self]:
        """Hold the job's write lock around several writes: they share one write number. A
        long computation runs first and applies inside: a registration whose section changed
        since its digest is refused.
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
        """The deformations a placement write made stale, dropped in the same write."""
        return self._run.job.clear_stale_deformations()

    def write(
        self,
        registrations: Sequence[Registration | HistoryEntry],
        *,
        angles: Sequence[float] | None = None,
    ) -> WriteResult:
        """Write *registrations* as one write: ``job.write``.

        An entry of ``section.history`` (:class:`~langslice.job.history.Registration`) puts
        that entry back: orientation, transform and deformation together.

        Each registration is one section's position, in-plane transform or deformation (a
        section makes them: ``placed_at``, ``transform_from``, ``deformation_from``,
        ``registration_from``). The positions are written first (clamped into the atlas range and
        reported; the stack then runs in the order of the positions), then the transforms,
        then the deformations (each replaces the section's deformation, or, made on top of
        it with ``start="current"``, keeps its steps before its own; a later change to the
        section's placement clears it). *angles* ``(pitch_deg, yaw_deg)`` sets the stack's
        cutting angles with them, one plane for every section: alone, or with every
        section's position. A registration made on another job's section refuses the call whole
        (``BAD_ARGUMENT``).

        A registration made or drawn at a candidate plane (``registration.at``, an engine's
        candidate) writes that plane too: its position, unless the call holds one for that
        section already, and its cutting angles for that section alone, so what is written
        is what its picture showed. Sections may hold angles of their own (a brain cut in
        two blocks); *angles* sets one plane for every section instead, and a registration made
        at other angles than those is refused on its row (``PRECONDITION``).

        The answer has one row per registration, in the order given: ``ok``, or why that
        registration was not written while the others were: ``STALE_INPUT`` (the section
        changed since the registration's digest), ``NOT_FOUND``, ``PRECONDITION``. A
        deformation's row carries the numbers of ``Registration.summary``. The call is refused
        whole, nothing written, for angles given with the positions of only some sections.

        A batch an engine returned (:class:`~langslice.job.registration.Registrations`) writes its
        registrations; each section with no registration in it, only failed candidates, gets one row
        after them with its first candidate's refusal, so ``ok`` is False when a fit failed. An
        entry that is neither a registration nor a history entry refuses the call whole
        (``BAD_ARGUMENT``).
        """
        asked = list(registrations)
        _refuse_unwritable(asked)
        unanswered = _failed_alone(registrations, asked)
        result = self._write_asked(asked, angles)
        if not unanswered or not result.accepted:
            return result
        rows = [failure.refusal.payload(section_id=failure.section) for failure in unanswered]
        return replace(result, rows=[*result.rows, *rows])

    def _write_asked(
        self,
        asked: list[Registration | HistoryEntry],
        angles: Sequence[float] | None,
    ) -> WriteResult:
        """:meth:`write` of *asked*, every entry a registration or a history entry."""
        here = Path(self._run.job.layout.folder).resolve()
        foreign = sorted(
            {
                item.id
                for item in asked
                if isinstance(item, Registration)
                and Path(item.reach.run.job.layout.folder).resolve() != here
            }
        )
        if foreign:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"registrations of another job's sections ({', '.join(foreign)}): "
                "write each with its own job's write",
            )
        asked = _with_planes(asked, _tilt(angles))
        entries = [at for at, item in enumerate(asked) if isinstance(item, HistoryEntry)]
        if entries:
            return self._logged(
                ["affine", "deformation"],
                lambda: self._with_history(asked, entries, angles),
            )
        given = [item for item in asked if isinstance(item, Registration)]
        tilt = _tilt(angles)
        properties = _properties(given, tilt)
        return self._logged(
            properties,
            lambda: self._write(given, tilt, properties),
            lambda result: {p.id: p.note for p in given if p.note and p.id in result.written},
        )

    def _with_history(
        self,
        asked: list[Registration | HistoryEntry],
        entries: list[int],
        angles: Sequence[float] | None,
    ) -> WriteResult:
        from langslice.job.changing.registrations import restore

        backs = [item for item in asked if isinstance(item, HistoryEntry)]
        rest = [item for item in asked if isinstance(item, Registration)]
        with self.writing():
            refusal = self._placement_refusal(
                rest, _tilt(angles), {item.id for item in backs if not item.held}
            )
            if refusal is not None:
                return WriteResult.refused(refusal)
            back_rows = restore(self._run.job, backs)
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

    def _placement_refusal(
        self,
        registrations: list[Registration],
        angles: tuple[float, float] | None,
        restored: set[str],
    ) -> RefusedError | None:
        """The placement part's whole-call refusal once *restored* are back, or None."""
        from langslice.job.changing import positions

        _, placed = self._open_rows(registrations, [{"id": p.id} for p in registrations], angles)
        todo = [
            (held.id, float(held.position_mm))
            for held in (registrations[at] for at in placed)
            if held.id not in restored and held.position_mm is not None
        ]
        if not todo and angles is None:
            return None
        try:
            positions.checked_request(self._run.job, todo, angles)
        except RefusedError as refusal:
            return refusal
        return None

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
                try:
                    done = positions.position_sections(job, workspace, todo, angles)
                except RefusedError as refusal:
                    return WriteResult.refused(refusal)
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
            before = job.snapshot()
            changed = False
            if angles is None:
                for at in open_rows:
                    turned = _new_angles(registrations[at])
                    if turned is None or "error" in rows[at]:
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
                if transform is None or "error" in rows[at]:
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
                job.commit(before)
            bent = [
                at
                for at in open_rows
                if registrations[at].full_map is not None and "error" not in rows[at]
            ]
            built = built_warps([registrations[at] for at in bent])
            for at, made in zip(bent, built, strict=True):
                if isinstance(made, RefusedError):
                    rows[at] = refused_row(registrations[at].id, made)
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

    def mark_damage(self, rows: Sequence[Mapping[str, Any]]) -> WriteResult:
        """Mark atlas regions a section has lost (``rows``: ``{"id", "regions", "note"?}``;
        empty regions clear the marks), as ``mark_damage`` does.
        """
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
        from langslice.job.changing import damage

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
                except RefusedError as refusal:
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
            before = job.snapshot()
            ref = register_layer(
                job.layout, record, SCRIPT_CALLER, self._call.id, layer, persist=job.persist
            )
            job.commit(before)
        return next(held_ref for held_ref in record.layers if held_ref.id == ref["id"])


def _warp_row(applied: WarpApplied) -> Written:
    if applied.refusal is not None:
        return refused_row(applied.id, applied.refusal)
    row: Written = {"id": applied.id, "status": "ok"}
    row.update(to_jsonable(applied.numbers or {}))
    return row


def _refuse_unwritable(asked: Sequence[object]) -> None:
    """Refuse a write (``BAD_ARGUMENT``) holding an entry that is neither a registration nor a
    history entry: such an entry would be written as nothing."""
    for at, item in enumerate(asked):
        if not isinstance(item, (Registration, HistoryEntry)):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"entry {at} is a {type(item).__name__}, which a write cannot hold: a write takes "
                "registrations (section.placed_at, transform_from, deformation_from, "
                "registration_from, an engine's Registrations) and entries of section.history; "
                "nothing was written",
            )


def _failed_alone(given: object, asked: Sequence[Registration | HistoryEntry]) -> list[Failed]:
    """The first failed candidate of each section of *given* (a batch an engine returned) that
    has no registration among *asked*."""
    if not isinstance(given, Registrations):
        return []
    named = {item.id for item in asked if isinstance(item, Registration)}
    alone: dict[str, Failed] = {}
    for failure in given.failed:
        if failure.section not in named:
            alone.setdefault(failure.section, failure)
    return list(alone.values())


def _with_planes(
    asked: list[Registration | HistoryEntry],
    tilt: tuple[float, float] | None,
) -> list[Registration | HistoryEntry]:
    """*asked* with candidate-plane positions added; conflicting angles refuse that row."""
    placed = {
        item.id for item in asked if isinstance(item, Registration) and item.position_mm is not None
    }
    out: list[Registration | HistoryEntry] = []
    for item in asked:
        if (
            isinstance(item, Registration)
            and item.at_position_mm is not None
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
        RefusalCode.PRECONDITION,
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
