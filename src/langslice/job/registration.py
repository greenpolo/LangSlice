"""What a fit gives for a section, not written: a :data:`Registration` (a :class:`Move`, an
:class:`AffineFit` or a :class:`FieldFit`), and the :class:`Registrations` an engine call returns.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from langslice.core.geometry.affine import IDENTITY_PARAMS, affine_grid
from langslice.core.jsonable import to_jsonable
from langslice.core.refusal import RefusedError, refusal_from
from langslice.core.stack.affine import Calibration, PhysicalAffine, StoredAffine
from langslice.core.stack.record_store import linear_key

if TYPE_CHECKING:
    from langslice.core.pictures.picture import Picture
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.job.changing.warps import MappedWarp
    from langslice.job.section import Reach, Section

Start = Literal["linear", "current"]
"""What a displacement field was made on: the linear placement, or the section's deformation."""

SCRIPT_KIND = "script"
"""The kind of the stored transform a registration writes."""


def inputs_digest(state: Stack, record: SectionRecord) -> str:
    """A digest of what a fit of *record* reads: its placement and its marked damage."""
    held = {"linear": linear_key(state, record), "damage": list(record.damaged_regions)}
    return hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()


def stale_refusal() -> RefusedError:
    """The refusal of a registration whose section changed since it was made."""
    return RefusedError(
        "This section's placement, damage or deformation changed while the "
        "fit ran; nothing was written for it. Run the fit again.",
    )


@dataclass(frozen=True)
class FitFacts:
    """How a method made a displacement field, kept in its record: the *method*, its *version*,
    *runtime_s* and *settings* (the method as ``repr`` gives it)."""

    method: str
    version: str = ""
    runtime_s: float = 0.0
    settings: str = ""


@dataclass(frozen=True, eq=False)
class Move:
    """The section moved to *position_mm* along the slicing axis, with *angles* ``(pitch_deg,
    yaw_deg)`` when given; not written. *id* names the section, *digest* is its inputs as
    read, *reach* the job and *kind* the tag."""

    id: str
    digest: str
    reach: Reach = field(repr=False)
    position_mm: float
    angles: tuple[float, float] | None = None
    kind: Literal["move"] = "move"

    @property
    def note(self) -> str:
        """A move carries no note."""
        return ""

    @property
    def section(self) -> Section:
        """The section, as it stands now."""
        return self.reach.section(self.id)

    @property
    def matrix(self) -> np.ndarray:
        """2x3: fixed image grid pixels to native atlas pixels at the position."""
        return _matrix(self)

    @property
    def map(self) -> np.ndarray:
        """``(H, W, 2)``: :attr:`matrix` at every fixed image grid pixel."""
        return affine_grid(self.matrix, self.section.fixed_size)

    @property
    def summary(self) -> dict[str, Any]:
        """Empty: a move holds no deformation."""
        return {}

    def at(
        self, *, position_mm: float | None = None, angles: Sequence[float] | None = None
    ) -> Move:
        """The move at another position and/or *angles*."""
        return replace(self, **_plane(self, position_mm, angles))

    def picture(self, *, resolution: int | None = None) -> Picture:
        """The overlay ``look`` draws with the registration applied, not written."""
        return _picture(self, resolution)

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Keep the registration in the file *path* (:meth:`Registrations.save`)."""
        return Registrations([self]).save(path)


@dataclass(frozen=True, eq=False)
class AffineFit:
    """The section's in-plane transform *transform*, held at the candidate *position_mm* and
    *angles* when given (a write writes them too); not written. *id* names the section,
    *digest* is its inputs as read, *reach* the job and *kind* the tag."""

    id: str
    digest: str
    reach: Reach = field(repr=False)
    transform: StoredAffine
    position_mm: float | None = None
    angles: tuple[float, float] | None = None
    kind: Literal["affine"] = "affine"

    @property
    def note(self) -> str:
        """The transform's note."""
        return str(self.transform.note or "")

    @property
    def section(self) -> Section:
        """The section, as it stands now."""
        return self.reach.section(self.id)

    @property
    def matrix(self) -> np.ndarray:
        """2x3: fixed image grid pixels to native atlas pixels under the transform, at the
        candidate plane (else the section's own)."""
        return _matrix(self)

    @property
    def map(self) -> np.ndarray:
        """``(H, W, 2)``: :attr:`matrix` at every fixed image grid pixel."""
        return affine_grid(self.matrix, self.section.fixed_size)

    @property
    def summary(self) -> dict[str, Any]:
        """Empty: a transform holds no deformation."""
        return {}

    def at(
        self, *, position_mm: float | None = None, angles: Sequence[float] | None = None
    ) -> AffineFit:
        """The transform at a candidate plane, which :attr:`matrix`, :attr:`map` and
        :meth:`picture` then use; a write writes that plane too."""
        return replace(self, **_plane(self, position_mm, angles))

    def picture(self, *, resolution: int | None = None) -> Picture:
        """The overlay ``look`` draws with the registration applied, not written."""
        return _picture(self, resolution)

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Keep the registration in the file *path* (:meth:`Registrations.save`)."""
        return Registrations([self]).save(path)


@dataclass(frozen=True, eq=False)
class FieldFit:
    """The section's displacement field: *native_xy* ``(H, W, 2)``, the native atlas pixel under
    each fixed image grid pixel centre (placement and deformation composed), made on *start*
    (*parent* the deformation key it was made on); at the candidate *position_mm* and *angles*
    when given; *inverse_xy* and *initial_xy* as :func:`~langslice.job.changing.warps.field_record`
    takes them; *fit* how a method made it; *note* is kept with it. Not written. *id* names the
    section, *digest* is its inputs as read, *reach* the job and *kind* the tag."""

    id: str
    digest: str
    reach: Reach = field(repr=False)
    native_xy: np.ndarray = field(repr=False)
    note: str = ""
    start: Start = "linear"
    parent: str | None = None
    position_mm: float | None = None
    angles: tuple[float, float] | None = None
    inverse_xy: np.ndarray | None = field(default=None, repr=False)
    initial_xy: np.ndarray | None = field(default=None, repr=False)
    fit: FitFacts | None = None
    kind: Literal["field"] = "field"

    @property
    def section(self) -> Section:
        """The section, as it stands now."""
        return self.reach.section(self.id)

    @property
    def matrix(self) -> np.ndarray:
        """2x3: the section's linear placement at the field's plane."""
        return _matrix(self)

    @property
    def map(self) -> np.ndarray:
        """``(H, W, 2)``: :attr:`native_xy`."""
        return np.asarray(self.native_xy, dtype=np.float64)

    @functools.cached_property
    def warp(self) -> MappedWarp:
        """The field as the record LangSlice stores, built the first time a picture, the summary
        or a write asks; refused once the section changed since the field was made."""
        from langslice.job.changing.warps import field_record

        return field_record(self)

    @property
    def summary(self) -> dict[str, Any]:
        """The deformation's numbers: ``displacement_mm`` max and median over the placed atlas
        footprint, ``fold_fraction`` and ``flags``."""
        return self.warp.numbers.to_json()

    def at(
        self, *, position_mm: float | None = None, angles: Sequence[float] | None = None
    ) -> FieldFit:
        """Refused: a displacement field holds on the plane it was made on."""
        raise RefusedError(
            "a displacement field holds on the plane it was made on: make it at a candidate "
            "plane with section.deformation_from(..., position_mm=, angles=)",
        )

    def picture(self, *, resolution: int | None = None) -> Picture:
        """The overlay ``look`` draws with the field applied, not written."""
        return _picture(self, resolution)

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Keep the registration in the file *path* (:meth:`Registrations.save`)."""
        return Registrations([self]).save(path)


Registration = Move | AffineFit | FieldFit
"""What a fit gives for one section, not written: ``job.write([registration])`` writes it."""

REGISTRATIONS = (Move, AffineFit, FieldFit)


def _plane(
    held: Registration, position_mm: float | None, angles: Sequence[float] | None
) -> dict[str, Any]:
    return {
        "position_mm": held.position_mm if position_mm is None else float(position_mm),
        "angles": held.angles if angles is None else (float(angles[0]), float(angles[1])),
    }


def _picture(held: Registration, resolution: int | None) -> Picture:
    from langslice.job.pictures import overlay_picture

    return overlay_picture(held.reach, held.id, held, resolution)


def _matrix(held: Registration) -> np.ndarray:
    record = held.reach.records.get(held.id)
    stored = held.transform if isinstance(held, AffineFit) else record.transform
    params = IDENTITY_PARAMS if stored is None else stored.params
    return placement_matrix(
        held.reach, record, params, position_mm=held.position_mm, angles=held.angles
    )


def is_current(held: Registration, state: Stack) -> bool:
    """Whether *held*'s section is still what it was made from (its digest, and the
    deformation a field made on it)."""
    record = state.by_id(held.id)
    if record is None or held.digest != inputs_digest(state, record):
        return False
    return not (
        isinstance(held, FieldFit)
        and held.start == "current"
        and record.deformation_key != held.parent
    )


def digest_now(reach: Reach, record: SectionRecord) -> str:
    """The digest of *record* as it stands (:func:`inputs_digest`)."""
    return inputs_digest(reach.run.state, record)


def position_registration(
    reach: Reach, record: SectionRecord, position_mm: float, *, digest: str | None = None
) -> Move:
    """*record* placed at *position_mm*."""
    value = float(position_mm)
    if not np.isfinite(value):
        raise RefusedError("position_mm must be finite")
    return Move(record.id, digest or digest_now(reach, record), reach, value)


def placement_matrix(
    reach: Reach,
    record: SectionRecord,
    params: Sequence[float],
    *,
    position_mm: float | None = None,
    angles: Sequence[float] | None = None,
) -> np.ndarray:
    """2x3: *record*'s fixed image grid pixels to native pixels for the stored numbers *params*,
    at its plane or the candidate one."""
    from langslice.job.section import linear_frame

    frame = linear_frame(reach, record, params, position_mm=position_mm, angles=angles)
    return frame.placement.pixels_to_plane(frame.spacing_mm)[:2]


def checked_matrix(matrix: object) -> np.ndarray:
    """*matrix* (2x3, or 3x3 with last row ``[0, 0, 1]``) as a 3x3; refused when degenerate or
    not finite."""
    given = np.asarray(matrix, dtype=np.float64)
    if given.shape == (3, 3) and not np.allclose(given[2], [0.0, 0.0, 1.0], atol=1e-9):
        raise RefusedError("3x3 matrix must be affine with bottom row [0, 0, 1]")
    if given.shape not in ((2, 3), (3, 3)):
        raise RefusedError(
            "matrix is the 2x3 or 3x3 map from fixed image grid pixels to native atlas pixels",
        )
    held = np.vstack([given[:2], [0.0, 0.0, 1.0]])
    if not np.isfinite(held).all() or abs(np.linalg.det(held[:2, :2])) < 1e-9:
        raise RefusedError("the map is degenerate or not finite")
    return held


def matrix_registration(
    reach: Reach,
    record: SectionRecord,
    matrix: object,
    *,
    note: str = "",
    digest: str | None = None,
    position_mm: float | None = None,
    angles: Sequence[float] | None = None,
) -> AffineFit:
    """The 2x3 map *matrix* (fixed image grid to native atlas pixels, at the candidate plane
    when given) as the transform LangSlice stores."""
    from langslice.core.geometry.affine import pixel_center_map
    from langslice.core.geometry.linear_placement import params_after_grid_step
    from langslice.job.section import linear_frame

    frame = linear_frame(reach, record, IDENTITY_PARAMS, position_mm=position_mm, angles=angles)
    step = frame.placement.plane_to_pixels(frame.spacing_mm) @ checked_matrix(matrix)
    params = params_after_grid_step(
        IDENTITY_PARAMS,
        frame.render_size,
        pixel_center_map(frame.render_size, frame.fixed_size),
        step,
    )
    made = params_registration(reach, record, params, note=note, digest=digest)
    return made.at(position_mm=position_mm, angles=angles)


def params_registration(
    reach: Reach,
    record: SectionRecord,
    params: Sequence[float],
    *,
    note: str = "",
    digest: str | None = None,
) -> AffineFit:
    """The six normalized numbers *params* as the transform LangSlice stores, with the affine
    parameters about the section's pivot and its calibration."""
    from langslice.core.atlas.planes import AtlasPlanes
    from langslice.core.geometry.affine import denormalized_affine
    from langslice.core.geometry.calibration import calibrate, physical_params
    from langslice.core.pictures.canvas import canvas_geometry
    from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice

    values = [float(v) for v in params]
    if len(values) != 6 or not np.isfinite(values).all():
        raise RefusedError("a transform is six finite numbers [a, b, tx, c, d, ty]")
    workspace, state = reach.run.workspace, reach.run.state
    rendered = render_slice(workspace, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, source = calibrate(state, workspace, record, rendered)
    try:
        planes = AtlasPlanes.at(
            workspace.atlas, state.plane, record.position_mm, record.pitch_deg, record.yaw_deg
        )
        geometry = canvas_geometry(rendered.size, um_per_px, planes)
    except ValueError as exc:
        raise RefusedError(f"{record.id}: {exc}") from exc
    ox, oy = (float(v) for v in geometry.section_offset)
    shift = np.array([[1.0, 0.0, ox], [0.0, 1.0, oy], [0.0, 0.0, 1.0]])
    back = np.array([[1.0, 0.0, -ox], [0.0, 1.0, -oy], [0.0, 0.0, 1.0]])
    in_section = np.vstack([denormalized_affine(values, rendered.size), [0.0, 0.0, 1.0]])
    on_canvas = (shift @ in_section @ back)[:2]
    canvas_w, canvas_h = geometry.size
    held = None if record.transform is None else record.transform.physical
    pivot = (float(held.pivot[0]), float(held.pivot[1])) if held and held.pivot else (0.5, 0.5)
    parameters = physical_params(
        on_canvas, pivot=(canvas_w * pivot[0], canvas_h * pivot[1]), um_per_px=um_per_px
    )
    affine = StoredAffine(
        kind=SCRIPT_KIND,
        params=tuple(values),
        physical=PhysicalAffine(**parameters, pivot=pivot),
        calibration=Calibration(section_um_per_px=round(float(um_per_px), 4), source=source),
        note=str(note or "").strip(),
    )
    return AffineFit(record.id, digest or digest_now(reach, record), reach, affine)


def map_registration(
    reach: Reach,
    record: SectionRecord,
    native_xy: object,
    *,
    note: str = "",
    start: Start = "linear",
    digest: str | None = None,
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    inverse_xy: object = None,
    initial_xy: object = None,
    fit: FitFacts | None = None,
) -> FieldFit:
    """The full map *native_xy* as the section's displacement field, checked now; stored (the
    residual over the linear placement, with its inverse) when it is drawn or written."""
    from langslice.job.changing.warps import checked_map
    from langslice.job.section import linear_frame

    if start not in ("linear", "current"):
        raise RefusedError("start is 'linear' or 'current'.")
    if (position_mm is not None or angles is not None) and start != "linear":
        raise RefusedError(
            "a map on a candidate plane is built from the linear placement: start is 'linear'.",
        )
    if record.transform is None:
        raise RefusedError(f"{record.id}: {reach.run.workspace.settings.missing_transform}")
    if start == "current" and record.deformation_key is None:
        raise RefusedError(f"{record.id} holds no deformation to build on: start is 'linear'.")
    size = linear_frame(reach, record, position_mm=position_mm, angles=angles).fixed_size

    def checked(given: object, what: str) -> np.ndarray | None:
        if given is None:
            return None
        return np.array(checked_map(record.id, given, size, what), dtype=np.float64)

    held = checked(native_xy, "the map")
    assert held is not None
    return FieldFit(
        record.id,
        digest or digest_now(reach, record),
        reach,
        held,
        note=str(note or "").strip(),
        start=start,
        parent=record.deformation_key if start == "current" else None,
        position_mm=None if position_mm is None else float(position_mm),
        angles=None if angles is None else (float(angles[0]), float(angles[1])),
        inverse_xy=checked(inverse_xy, "the inverse"),
        initial_xy=checked(initial_xy, "the initial map"),
        fit=fit,
    )


@dataclass(frozen=True)
class Failed:
    """A candidate that gave no registration: its section, the plane it was asked at (None for
    the section's own) and the refusal."""

    section: str
    position_mm: float | None
    angles: tuple[float, float] | None
    refusal: RefusedError


SAVE_FORMAT = 4
"""The layout :meth:`Registrations.save` writes; a file of another is refused."""


class _Saved(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    digest: str
    angles: tuple[float, float] | None = None


class _SavedMove(_Saved):
    kind: Literal["move"]
    position_mm: float


class _SavedAffine(_Saved):
    kind: Literal["affine"]
    transform: StoredAffine
    position_mm: float | None = None


class _SavedField(_Saved):
    kind: Literal["field"]
    position_mm: float | None = None
    index: int
    linear: list[list[float]]
    note: str
    start: Start
    parent: str | None
    fit: FitFacts | None


class _SavedFailure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    section: str
    position_mm: float | None
    angles: tuple[float, float] | None
    status: Literal["error", "refused"]
    facts: dict[str, JsonValue]


class _SavedFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal[4]
    job: str | None
    items: list[Annotated[_SavedMove | _SavedAffine | _SavedField, Field(discriminator="kind")]]
    failed: list[_SavedFailure]


class Registrations(list[Registration]):
    """The registrations an engine call made, in order, not written; :attr:`failed` holds the
    candidates that gave none, each with its refusal. ``job.write(found)`` writes them,
    :meth:`save` keeps them in a file and :meth:`load` reads them back."""

    def __init__(self, made: Iterable[Registration] = (), failed: Iterable[Failed] = ()) -> None:
        super().__init__(made)
        self.failed: list[Failed] = list(failed)

    def __repr__(self) -> str:
        sections = len({registration.id for registration in self})
        return f"Registrations({len(self)} over {sections} section(s), {len(self.failed)} failed)"

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Keep the registrations and the failures in the ``.npz`` *path* for a later script
        (:meth:`load`), each with its section's digest so a write after loading still refuses
        a stale one; a field as its float16 residual over its linear placement. Written under
        another name and renamed into place."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs = {str(Path(r.reach.run.job.layout.folder).resolve()) for r in self}
        arrays: dict[str, np.ndarray] = {}
        header = _SavedFile(
            format=SAVE_FORMAT,
            job=next(iter(jobs)) if len(jobs) == 1 else None,
            items=[_kept(at, registration, arrays) for at, registration in enumerate(self)],
            failed=[
                _SavedFailure(
                    section=failure.section,
                    position_mm=failure.position_mm,
                    angles=failure.angles,
                    status="refused" if failure.refusal.status.value == "refused" else "error",
                    facts=to_jsonable(failure.refusal.facts),
                )
                for failure in self.failed
            ],
        )
        partial = target.with_name(f".{target.name}.{os.getpid()}.part")
        with partial.open("wb") as handle:
            arrays["header"] = np.array(header.model_dump_json())
            np.savez_compressed(handle, allow_pickle=False, **arrays)
        os.replace(partial, target)
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str], job: Any) -> Registrations:
        """The registrations :meth:`save` kept in *path*, bound to *job*
        (``langslice.open_job(...)``) again; a file saved from another job is refused."""
        try:
            with np.load(Path(path), allow_pickle=False) as held:
                header = _SavedFile.model_validate_json(str(held["header"]))
                arrays = {name: np.asarray(held[name]) for name in held.files if name != "header"}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, ValidationError):
            raise RefusedError(f"{path} is not saved registrations") from None
        here = str(Path(job.folder).resolve())
        if header.job is not None and header.job != here:
            raise RefusedError(
                f"{path} holds registrations of the job in {header.job}, not of {here}",
            )
        made = [_read_back(item, arrays, job.section(item.id).reach) for item in header.items]
        failed = [
            Failed(
                item.section,
                item.position_mm,
                item.angles,
                refusal_from(item.status, item.facts),
            )
            for item in header.failed
        ]
        return cls(made, failed)


def _kept(
    at: int, held: Registration, arrays: dict[str, np.ndarray]
) -> _SavedMove | _SavedAffine | _SavedField:
    """*held* as :meth:`Registrations.save` keeps it, its arrays put in *arrays*."""
    base = {"id": held.id, "digest": held.digest, "angles": held.angles}
    match held:
        case Move():
            return _SavedMove(kind="move", position_mm=held.position_mm, **base)
        case AffineFit():
            return _SavedAffine(
                kind="affine", transform=held.transform, position_mm=held.position_mm, **base
            )
        case FieldFit():
            linear = held.matrix
            native = held.map
            arrays[f"residual_{at}"] = (native - affine_grid(linear, native.shape[1::-1])).astype(
                np.float16
            )
            for name, grid in (("inverse", held.inverse_xy), ("initial", held.initial_xy)):
                if grid is not None:
                    arrays[f"{name}_{at}"] = np.asarray(grid, dtype=np.float32)
            return _SavedField(
                kind="field",
                index=at,
                linear=linear.tolist(),
                note=held.note,
                start=held.start,
                parent=held.parent,
                fit=held.fit,
                position_mm=held.position_mm,
                **base,
            )


def _read_back(
    item: _SavedMove | _SavedAffine | _SavedField, arrays: dict[str, np.ndarray], reach: Reach
) -> Registration:
    """One registration :func:`_kept` kept, bound to *reach*."""
    match item:
        case _SavedMove():
            return Move(item.id, item.digest, reach, item.position_mm, item.angles)
        case _SavedAffine():
            return AffineFit(
                item.id, item.digest, reach, item.transform, item.position_mm, item.angles
            )
        case _SavedField():
            residual = np.asarray(arrays[f"residual_{item.index}"], dtype=np.float64)
            linear = np.asarray(item.linear, dtype=np.float64)

            def grid(name: str) -> np.ndarray | None:
                kept = arrays.get(f"{name}_{item.index}")
                return None if kept is None else np.asarray(kept, dtype=np.float64)

            return FieldFit(
                item.id,
                item.digest,
                reach,
                affine_grid(linear, residual.shape[1::-1]) + residual,
                note=item.note,
                start=item.start,
                parent=item.parent,
                position_mm=item.position_mm,
                angles=item.angles,
                inverse_xy=grid("inverse"),
                initial_xy=grid("initial"),
                fit=item.fit,
            )
