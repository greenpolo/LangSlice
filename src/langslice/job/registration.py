"""What a fit gives for a section, not written yet: the :class:`Registration`, and the
:class:`Registrations` an engine call over several sections returns.
"""

from __future__ import annotations

import copy
import json
import os
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.affine import IDENTITY_PARAMS
from langslice.core.jsonable import to_jsonable
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.affine import (
    Calibration,
    PhysicalAffine,
    StoredAffine,
    fit_images_read,
)
from langslice.core.stack.deformation import DeformationRef
from langslice.job.caller import SCRIPT_CALLER, script_provenance
from langslice.job.section import Section, linear_frame, section_of
from langslice.job.stale import section_inputs, stale_refusal
from langslice.runtime.machine import io_threads

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.job.changing.warps import MappedWarp
    from langslice.job.picture import Picture
    from langslice.job.section import Reach


@dataclass(frozen=True)
class FullMap:
    """A displacement field as a method gave it: *native_xy*, the native atlas pixel ``[x, y]``
    under each fixed image grid pixel centre (linear placement and deformation composed, a copy of
    the method's array), and what its record keeps. LangSlice builds the record it stores (the
    residual over the linear placement and its inverse) only when the registration is drawn or
    written.
    *linear_key* and *parent_key* are the linear placement and the deformation it was made on;
    *inverse_xy* and *initial_xy* are the map's inverse and what it was built on, when the method
    gave them (:func:`~langslice.job.changing.warps.warp_from_map`).
    """

    native_xy: np.ndarray
    method: str
    step: dict[str, Any]
    provenance: dict[str, Any]
    weights: np.ndarray | None
    start: str
    settings: dict[str, Any]
    engine_settings: dict[str, Any]
    engine_version: str
    linear_key: str
    parent_key: str | None
    inverse_xy: np.ndarray | None = None
    initial_xy: np.ndarray | None = None


@dataclass(frozen=True)
class Registration:
    """What a fit gives for one section: its transform and/or displacement field, and the
    position it moves the section to, not written. ``job.write([registration])`` writes it;
    :meth:`save` keeps it in a file; dropping it discards it.

    A section makes one (``section.placed_at(position_mm)``, ``transform_from(matrix)``,
    ``deformation_from(native_xy)``, ``registration_from(result)``), and so do the engines
    (``langslice.register(section, method)``).

    Attributes
    ----------
    id
        The section's filename.
    digest
        The section's digest as the fit read it (``section.digest``; the section when the
        registration was made by default). A write refuses the registration (``STALE_INPUT``)
        once the section has changed since.
    position_mm
        The position it moves the section to, atlas millimetres along the slicing axis; None
        when it moves nothing along the slicing axis.
    transform
        The in-plane transform, as ``section.affine`` gives a section's: ``params`` (the six
        normalized numbers), ``physical`` (affine parameters), ``mirrored``, ``note`` and, from a
        native fit, the ``fit`` it ran at; None without one.
    at_position_mm, at_angles
        The candidate plane it holds at (:meth:`at`), millimetres and ``(pitch_deg, yaw_deg)``;
        None for the section's own. A write writes that plane too.
    full_map
        The displacement field as the method gave it; None without one (:attr:`map` reads it).
    """

    id: str
    digest: str
    _at: Reach = field(repr=False, compare=False)
    position_mm: float | None = None
    transform: StoredAffine | None = field(default=None, repr=False)
    at_position_mm: float | None = None
    at_angles: tuple[float, float] | None = None
    full_map: FullMap | None = field(default=None, repr=False, compare=False)
    _built: dict[str, MappedWarp] = field(
        default_factory=dict[str, "MappedWarp"], init=False, repr=False, compare=False
    )

    @property
    def reach(self) -> Reach:
        """How the registration reaches the job its section belongs to."""
        return self._at

    @property
    def section(self) -> Section:
        """The section the registration is for, as it stands now."""
        return section_of(self._at, self._at.records.get(self.id))

    @property
    def warp(self) -> MappedWarp | None:
        """The displacement field as the record LangSlice stores, built the first time it is
        asked for (a picture or a write asks); None without one. ``STALE_INPUT`` when the
        section's placement, or the deformation it was made on, changed since.
        """
        if self.full_map is None:
            return None
        held = self._built.get("warp")
        if held is None:
            held = _built_warp(self, self.full_map)
            self._built["warp"] = held
        return held

    @property
    def deformation(self) -> DeformationRef | None:
        """The deformation, as ``section.deformation`` will give it once written: its ``key`` and
        its one step (``steps``); its numbers are :attr:`summary` and its pixel map :attr:`map`.
        None without one.
        """
        warp = self.warp
        return None if warp is None else drawn_reference(warp)

    @property
    def summary(self) -> dict[str, Any]:
        """The deformation's numbers (``displacement_mm`` max and median over the placed atlas
        footprint, ``fold_fraction``, ``flags``); empty without a deformation.
        """
        warp = self.warp
        return {} if warp is None else copy.deepcopy(warp.numbers)

    @property
    def meta(self) -> dict[str, Any]:
        """The facts the engine or script that made the displacement field recorded with it (an
        engine's own are named in its docstring, such as ``off_plane_um``); empty without one.
        """
        if self.full_map is None:
            return {}
        held = self.full_map.provenance.get("script") or {}
        return copy.deepcopy(dict(held.get("meta") or {}))

    @property
    def note(self) -> str:
        """The note the transform or the displacement field carries."""
        if self.full_map is not None:
            return str(self.full_map.step.get("note") or "")
        return "" if self.transform is None else str(self.transform.note or "")

    def at(
        self, *, position_mm: float | None = None, angles: Sequence[float] | None = None
    ) -> Registration:
        """The registration at a candidate plane: *position_mm* and/or *angles* ``(pitch_deg,
        yaw_deg)``, which :attr:`matrix`, :attr:`map` and :meth:`picture` then use in place of the
        section's own. A write writes that position and those angles for the section too, so
        what is written is what the picture showed.
        """
        if self.full_map is not None:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "a displacement field holds on the plane it was made on: make it at a candidate "
                "plane with section.deformation_from(..., position_mm=, angles=)",
            )
        return replace(
            self,
            at_position_mm=self.at_position_mm if position_mm is None else float(position_mm),
            at_angles=self.at_angles if angles is None else (float(angles[0]), float(angles[1])),
        )

    @property
    def plane_mm(self) -> float | None:
        """The position the registration is drawn at: its candidate plane's, else the one it
        moves the section to; None for the section's own.
        """
        return self.position_mm if self.at_position_mm is None else self.at_position_mm

    @property
    def matrix(self) -> np.ndarray:
        """The section's linear placement under the registration, as the 2x3 map from fixed
        image grid pixels (``section.image()``) to native atlas pixels: the form
        ``section.transform_from`` takes, and what ``section.native_xy(matrix)`` takes to put the
        atlas on the section's grid. It holds at the candidate plane (:meth:`at`), else at the
        position the registration gives, else at the section's own, with the registration's
        transform (else the section's).
        """
        reach = self._at
        record = reach.records.get(self.id)
        held = self.transform or record.transform
        params = list(IDENTITY_PARAMS) if held is None else [float(v) for v in held.params]
        return placement_matrix(
            reach, record, params, position_mm=self.plane_mm, angles=self.at_angles
        )

    @property
    def map(self) -> np.ndarray:
        """``(H, W, 2)`` float: the native atlas pixel ``[x, y]`` under each fixed image grid pixel
        centre with the registration applied. A displacement field's whole map (placement and
        deformation composed, the array ``section.deformation_from`` took); otherwise
        :attr:`matrix` over the fixed image grid.
        """
        if self.full_map is not None:
            return np.asarray(self.full_map.native_xy, dtype=np.float64)
        reach = self._at
        width, height = linear_frame(reach, reach.records.get(self.id), IDENTITY_PARAMS).fixed_size
        return _affine_grid(self.matrix, width, height)

    def picture(self, *, resolution: int | None = None) -> Picture:
        """The overlay ``look`` draws of the section with the registration applied
        (``section.overlay(registration)``): nothing is saved or written."""
        from langslice.job.pictures import overlay_picture

        return overlay_picture(self._at, self.id, self, resolution)

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Keep the registration in the file *path* (:meth:`Registrations.save`)."""
        return Registrations([self]).save(path)


def _affine_grid(matrix: np.ndarray, width: int, height: int) -> np.ndarray:
    """``(H, W, 2)``: the 2x3 *matrix* applied to every pixel centre of a ``(W, H)`` grid."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack(
        [
            matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2],
            matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2],
        ],
        axis=-1,
    )


def _built_warp(registration: Registration, given: FullMap) -> MappedWarp:
    """*given* as the record LangSlice stores, on the section as it stands now; ``STALE_INPUT``
    when that is not the placement (or the deformation) it was made on, ``FIT_FAILED`` when the
    record cannot be built."""
    from langslice.job.changing import warps

    reach = registration.reach
    try:
        made = warps.warp_from_map(
            reach.run.job,
            reach.run.workspace,
            registration.id,
            given.native_xy,
            method=given.method,
            step=given.step,
            provenance=given.provenance,
            weights=given.weights,
            start=given.start,
            settings=given.settings,
            engine_settings=given.engine_settings,
            engine_version=given.engine_version,
            position_mm=registration.at_position_mm,
            angles=registration.at_angles,
            inverse_xy=given.inverse_xy,
            initial_xy=given.initial_xy,
        )
    except RefusedError:
        raise
    except ENGINE_FAILURES as exc:
        raise RefusedError(
            RefusalCode.FIT_FAILED,
            f"{registration.id}: the displacement field could not be stored "
            f"({type(exc).__name__}: {exc})",
        ) from exc
    if made.linear_key != given.linear_key or made.parent_key != given.parent_key:
        raise stale_refusal()
    return made


def built_warps(registrations: Sequence[Registration]) -> list[MappedWarp | RefusedError]:
    """Each registration's :attr:`Registration.warp`, or why it has none, built on as many
    threads as the machine opens images on."""

    def one(registration: Registration) -> MappedWarp | RefusedError:
        try:
            warp = registration.warp
        except RefusedError as refusal:
            return refusal
        assert warp is not None
        return warp

    at_once = min(len(registrations), io_threads())
    if at_once <= 1:
        return [one(registration) for registration in registrations]
    with ThreadPoolExecutor(at_once, thread_name_prefix="build-warp") as pool:
        return list(pool.map(one, registrations))


def drawn_reference(warp: MappedWarp) -> DeformationRef:
    """The deformation a section holds while a registration's *warp* is drawn, with no record
    folder."""
    return DeformationRef(key=warp.key, linear_key=warp.linear_key, steps=(dict(warp.step),))


DEGENERATE_DET = 1e-9


def is_invertible(matrix: Any) -> bool:
    """Whether the 2x2 or 3x3 *matrix* is finite with determinant >= ``DEGENERATE_DET``."""
    m = np.asarray(matrix, dtype=np.float64)
    return bool(np.isfinite(m).all() and abs(np.linalg.det(m[:2, :2])) >= DEGENERATE_DET)


def digest_now(reach: Reach, record: SectionRecord) -> str:
    """The digest of *record* as it stands (:func:`langslice.job.stale.section_inputs`)."""
    return section_inputs(reach.run.state, record, deformation=True)


def is_stale(reach: Reach, registration: Registration) -> bool:
    """Whether *registration*'s section changed since its digest was taken."""
    record = reach.run.state.by_id(registration.id)
    if record is None:
        return False
    state = reach.run.state
    now = {section_inputs(state, record, deformation=flag) for flag in (False, True)}
    return registration.digest not in now


def position_registration(reach: Reach, record: SectionRecord, position_mm: float) -> Registration:
    """*record* placed at *position_mm*, as a registration."""
    value = float(position_mm)
    if not np.isfinite(value):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "position_mm must be finite")
    return Registration(
        id=record.id, digest=digest_now(reach, record), _at=reach, position_mm=value
    )


def placement_matrix(
    reach: Reach,
    record: SectionRecord,
    params: Sequence[float],
    *,
    position_mm: float | None = None,
    angles: Sequence[float] | None = None,
) -> np.ndarray:
    """The 2x3 map from *record*'s fixed image grid pixels to native pixels for the numbers
    *params*."""
    frame = linear_frame(reach, record, params, position_mm=position_mm, angles=angles)
    return frame.placement.pixels_to_plane(frame.spacing_mm)[:2]


def matrix_registration(
    reach: Reach,
    record: SectionRecord,
    matrix: Any,
    *,
    note: str = "",
    images: Sequence[str] = (),
    digest: str | None = None,
    position_mm: float | None = None,
    angles: Sequence[float] | None = None,
    fit: Mapping[str, Any] | None = None,
) -> Registration:
    """The 2x3 map *matrix* (fixed image grid to native atlas pixels) as the transform LangSlice
    stores: a refinement of the section's current placement, held at the candidate plane when
    *position_mm* and/or *angles* are given; ``BAD_ARGUMENT`` for a degenerate map.
    """
    from langslice.core.geometry.affine import pixel_center_map
    from langslice.core.geometry.linear_placement import params_after_grid_step

    frame = linear_frame(reach, record, IDENTITY_PARAMS, position_mm=position_mm, angles=angles)
    given = np.asarray(matrix, dtype=np.float64)
    if given.shape == (3, 3):
        if not np.allclose(given[2], [0.0, 0.0, 1.0], atol=1e-9):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "3x3 matrix must be affine with bottom row [0, 0, 1]",
            )
        m = given
    elif given.size == 6:
        m = np.vstack([given.reshape(2, 3), [0.0, 0.0, 1.0]])
    else:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "matrix is the 2x3 or 3x3 map from fixed image grid pixels to native atlas pixels",
        )
    if not is_invertible(m):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "the map is degenerate or not finite")
    step = frame.placement.plane_to_pixels(frame.spacing_mm) @ m
    params = params_after_grid_step(
        IDENTITY_PARAMS,
        frame.render_size,
        pixel_center_map(frame.render_size, frame.fixed_size),
        step,
    )
    made = params_registration(
        reach, record, params, note=note, images=images, digest=digest, fit=fit
    )
    if position_mm is None and angles is None:
        return made
    return made.at(position_mm=position_mm, angles=angles)


def params_registration(
    reach: Reach,
    record: SectionRecord,
    params: Sequence[float],
    *,
    note: str = "",
    images: Sequence[str] = (),
    digest: str | None = None,
    fit: Mapping[str, Any] | None = None,
) -> Registration:
    """The six normalized numbers *params* as the transform LangSlice stores, with the affine
    parameters about the section's pivot, its calibration, mirroring and the *images* the method
    read.
    """
    from langslice.core.geometry.affine import decompose_affine, denormalized_affine
    from langslice.core.geometry.calibration import calibrate, physical_params
    from langslice.core.pictures.canvas import canvas_geometry
    from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice

    values = [float(v) for v in params]
    if len(values) != 6 or not np.isfinite(values).all():
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, "a transform is six finite numbers [a, b, tx, c, d, ty]"
        )
    workspace, state = reach.run.workspace, reach.run.state
    rendered = render_slice(workspace, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, source = calibrate(state, workspace, record, rendered)
    try:
        geometry = canvas_geometry(
            rendered.size,
            um_per_px,
            workspace.atlas,
            record.position_mm,
            state.plane,
            record.pitch_deg,
            record.yaw_deg,
        )
    except ValueError as exc:
        raise RefusedError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
    in_section = denormalized_affine(values, rendered.size)
    ox, oy = (float(v) for v in geometry.section_offset)
    shift = np.array([[1.0, 0.0, ox], [0.0, 1.0, oy], [0.0, 0.0, 1.0]])
    back = np.array([[1.0, 0.0, -ox], [0.0, 1.0, -oy], [0.0, 0.0, 1.0]])
    on_canvas = (shift @ np.vstack([in_section, [0.0, 0.0, 1.0]]) @ back)[:2]
    canvas_w, canvas_h = geometry.size
    parameters_now = None if record.transform is None else record.transform.physical
    held_pivot = None if parameters_now is None else parameters_now.pivot
    pivot = (float(held_pivot[0]), float(held_pivot[1])) if held_pivot else (0.5, 0.5)
    parameters = physical_params(
        on_canvas, pivot=(canvas_w * pivot[0], canvas_h * pivot[1]), um_per_px=um_per_px
    )
    scale = round(float(um_per_px), 4)
    affine = StoredAffine(
        kind=SCRIPT_CALLER,
        params=tuple(values),
        physical=PhysicalAffine(
            rotation_deg=parameters["rotation_deg"],
            scale_x=parameters["scale_x"],
            scale_y=parameters["scale_y"],
            translate_x_mm=parameters["translate_x_mm"],
            translate_y_mm=parameters["translate_y_mm"],
            shear=parameters["shear"],
            pivot=pivot,
        ),
        calibration=Calibration(section_um_per_px=scale, source=source),
        mirrored=bool(decompose_affine(values)["mirrored"]),
        note=str(note or "").strip(),
        fit_images=fit_images_read(images),
    )
    if fit is not None:
        affine = StoredAffine.from_json({**affine.to_json(), "fit": dict(fit)})
    return Registration(
        id=record.id,
        digest=digest_now(reach, record) if digest is None else str(digest),
        _at=reach,
        transform=affine,
    )


def map_registration(
    reach: Reach,
    record: SectionRecord,
    native_xy: Any,
    *,
    note: str = "",
    meta: Mapping[str, Any] | None = None,
    weights: Any = None,
    provenance: Mapping[str, Any] | None = None,
    start: str = "linear",
    settings: Mapping[str, Any] | None = None,
    engine_settings: Mapping[str, Any] | None = None,
    engine_version: str = "",
    digest: str | None = None,
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    inverse_xy: Any = None,
    initial_xy: Any = None,
) -> Registration:
    """The full map *native_xy* as the section's displacement field, checked now and stored (the
    residual over the section's linear placement, moved to a candidate plane if given, with its
    inverse) when it is drawn or written. *inverse_xy* and *initial_xy* are as
    :func:`~langslice.job.changing.warps.warp_from_map` takes them.
    """
    from langslice.core.stack import record_store
    from langslice.job.changing import warps

    call = reach.call
    call.begin()
    try:
        plain_meta = to_jsonable(dict(meta or {}), strict=True)
        json.dumps(plain_meta)
    except (TypeError, ValueError) as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"meta is JSON values: {exc}") from exc
    if start not in tuple(record_store.FitStart):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "start is 'linear' or 'current'.")
    on_plane = position_mm is not None or angles is not None
    if on_plane and start != record_store.FitStart.LINEAR:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "a map on a candidate plane is built from the linear placement: start is 'linear'.",
        )
    state, held = reach.run.state, record
    if on_plane:
        state, held = warps.trial_placement(state, record, position_mm, angles)
    if held.transform is None:
        raise RefusedError(
            RefusalCode.PRECONDITION,
            f"{record.id}: {reach.run.workspace.settings.missing_transform}",
        )
    size = linear_frame(reach, record, position_mm=position_mm, angles=angles).fixed_size
    parent_key = None
    if start == record_store.FitStart.CURRENT:
        parent_key = record.deformation_key
        if parent_key is None:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{record.id} holds no deformation to build on: start is 'linear'.",
            )
    array = warps.checked_map(record.id, native_xy, size)
    inverse = None if inverse_xy is None else warps.checked_map(record.id, inverse_xy, size)
    initial = None if initial_xy is None else warps.checked_map(record.id, initial_xy, size)
    text = str(note or "").strip()
    given = to_jsonable(dict(provenance or {}), strict=True)
    full_map = FullMap(
        native_xy=np.array(array),
        method=SCRIPT_CALLER,
        step={"note": text} if text else {},
        provenance={
            **script_provenance(call.id, text, plain_meta),
            "input": "full map: fit-grid pixel centres to native atlas pixels",
            **given,
        },
        weights=warps.checked_weights(record.id, weights, size),
        start=str(start),
        settings=to_jsonable(dict(settings or {}), strict=True),
        engine_settings=to_jsonable(dict(engine_settings or {}), strict=True),
        engine_version=str(engine_version or ""),
        linear_key=record_store.linear_key(state, held),
        parent_key=parent_key,
        inverse_xy=None if inverse is None else np.array(inverse),
        initial_xy=None if initial is None else np.array(initial),
    )
    return Registration(
        id=record.id,
        digest=digest_now(reach, record) if digest is None else str(digest),
        _at=reach,
        position_mm=None if position_mm is None else float(position_mm),
        at_position_mm=None if position_mm is None else float(position_mm),
        at_angles=None if angles is None else (float(angles[0]), float(angles[1])),
        full_map=full_map,
    )


@dataclass(frozen=True)
class Failed:
    """A candidate that gave no registration: its section, the plane it was asked at (None for
    the section's own) and the refusal.
    """

    section: str
    position_mm: float | None
    angles: tuple[float, float] | None
    refusal: RefusedError


SAVE_FORMAT = 3
"""The layout :meth:`Registrations.save` writes; a file of another is refused."""


class Registrations(list[Registration]):
    """The registrations an engine call made, in order, not written; :attr:`failed` holds the
    candidates that gave none, each with its refusal. A list: ``job.write(found)`` writes it,
    :meth:`save` keeps it in a file and :meth:`load` reads it back.
    """

    def __init__(self, made: Iterable[Registration] = (), failed: Iterable[Failed] = ()) -> None:
        super().__init__(made)
        self.failed: list[Failed] = list(failed)

    def __repr__(self) -> str:
        sections = len({registration.id for registration in self})
        return f"Registrations({len(self)} over {sections} section(s), {len(self.failed)} failed)"

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Keep the registrations and the failures in the file *path* (a ``.npz``) for a later
        script (:meth:`load`): each with the digest of the section it was computed from, so a
        write after loading still refuses one whose section changed since (``STALE_INPUT``). A
        transform is kept as its numbers; a displacement field as its residual over the linear
        placement it was made at, float16, with that placement. The file is written under
        another name and renamed into place, so a reader never opens half of one.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs = {str(Path(r.reach.run.job.layout.folder).resolve()) for r in self}
        arrays: dict[str, np.ndarray] = {}
        items = [_kept(at, registration, arrays) for at, registration in enumerate(self)]
        header = {
            "format": SAVE_FORMAT,
            "job": next(iter(jobs)) if len(jobs) == 1 else None,
            "items": items,
            "failed": [_failure_kept(failure) for failure in self.failed],
        }
        packed: dict[str, Any] = {"header": np.array(json.dumps(header)), **arrays}
        partial = target.with_name(f".{target.name}.{os.getpid()}.part")
        with partial.open("wb") as handle:
            np.savez_compressed(handle, **packed)
        os.replace(partial, target)
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str], job: Any) -> Registrations:
        """The registrations :meth:`save` kept in *path*, bound to *job*
        (``langslice.open_job(...)``) again, ready to draw and to ``job.write``. A file saved
        from another job is refused (``BAD_ARGUMENT``).
        """
        not_saved = RefusedError(RefusalCode.BAD_ARGUMENT, f"{path} is not saved registrations")
        try:
            with np.load(Path(path), allow_pickle=False) as held:
                header = json.loads(str(held["header"]))
                arrays = {name: np.asarray(held[name]) for name in held.files if name != "header"}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            raise not_saved from exc
        if not isinstance(header, dict) or header.get("format") != SAVE_FORMAT:
            raise not_saved
        saved_from = header.get("job")
        here = str(Path(job.folder).resolve())
        if saved_from is not None and saved_from != here:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{path} holds registrations of the job in {saved_from}, not of {here}",
            )
        made = [_read_back(item, arrays, job.section(item["id"]).reach) for item in header["items"]]
        return cls(made, [_failure_read(item) for item in header["failed"]])


def _kept(at: int, registration: Registration, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """*registration* as :meth:`Registrations.save` keeps it, its arrays put in *arrays*."""
    kept: dict[str, Any] = {
        "id": registration.id,
        "digest": registration.digest,
        "position_mm": registration.position_mm,
        "at_position_mm": registration.at_position_mm,
        "at_angles": None if registration.at_angles is None else list(registration.at_angles),
        "transform": None if registration.transform is None else registration.transform.to_json(),
        "full_map": None,
    }
    given = registration.full_map
    if given is None:
        return kept
    native = np.asarray(given.native_xy, dtype=np.float64)
    height, width = native.shape[:2]
    linear = registration.matrix
    arrays[f"residual_{at}"] = (native - _affine_grid(linear, width, height)).astype(np.float16)
    if given.weights is not None:
        arrays[f"weights_{at}"] = given.weights
    for name, grid in (("inverse", given.inverse_xy), ("initial", given.initial_xy)):
        if grid is not None:
            arrays[f"{name}_{at}"] = np.asarray(grid, dtype=np.float32)
    kept["full_map"] = {
        "index": at,
        "linear": linear.tolist(),
        "method": given.method,
        "step": given.step,
        "provenance": given.provenance,
        "start": given.start,
        "settings": given.settings,
        "engine_settings": given.engine_settings,
        "engine_version": given.engine_version,
        "linear_key": given.linear_key,
        "parent_key": given.parent_key,
    }
    return kept


def _read_back(item: dict[str, Any], arrays: dict[str, np.ndarray], reach: Reach) -> Registration:
    """One registration :func:`_kept` kept, bound to *reach*."""
    angles = item["at_angles"]
    held = item["full_map"]
    full_map = None
    if held is not None:
        index = int(held["index"])
        residual = np.asarray(arrays[f"residual_{index}"], dtype=np.float64)
        height, width = residual.shape[:2]
        linear = np.asarray(held["linear"], dtype=np.float64)
        weights = arrays.get(f"weights_{index}")
        inverse, initial = arrays.get(f"inverse_{index}"), arrays.get(f"initial_{index}")
        full_map = FullMap(
            native_xy=_affine_grid(linear, width, height) + residual,
            method=str(held["method"]),
            step=dict(held["step"]),
            provenance=dict(held["provenance"]),
            weights=weights,
            start=str(held["start"]),
            settings=dict(held["settings"]),
            engine_settings=dict(held["engine_settings"]),
            engine_version=str(held["engine_version"]),
            linear_key=str(held["linear_key"]),
            parent_key=held["parent_key"],
            inverse_xy=None if inverse is None else np.asarray(inverse, dtype=np.float64),
            initial_xy=None if initial is None else np.asarray(initial, dtype=np.float64),
        )
    return Registration(
        id=str(item["id"]),
        digest=str(item["digest"]),
        _at=reach,
        position_mm=item["position_mm"],
        transform=None if item["transform"] is None else StoredAffine.from_json(item["transform"]),
        at_position_mm=item["at_position_mm"],
        at_angles=None if angles is None else (float(angles[0]), float(angles[1])),
        full_map=full_map,
    )


def _failure_kept(failure: Failed) -> dict[str, Any]:
    refusal = failure.refusal
    return {
        "section": failure.section,
        "position_mm": failure.position_mm,
        "angles": None if failure.angles is None else list(failure.angles),
        "code": refusal.code,
        "status": refusal.status,
        "facts": to_jsonable(refusal.facts),
    }


def _failure_read(item: dict[str, Any]) -> Failed:
    angles = item["angles"]
    code = str(item["code"])
    refusal = RefusedError(code, status=item["status"], **dict(item["facts"]))
    return Failed(
        str(item["section"]),
        item["position_mm"],
        None if angles is None else (float(angles[0]), float(angles[1])),
        refusal,
    )
