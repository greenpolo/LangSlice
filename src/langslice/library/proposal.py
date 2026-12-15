"""A result that is not written yet: the :class:`Proposal`.

A method's answer for one section (a position, an in-plane transform or a
deformation) in the form LangSlice stores it, with the digest of the section
it was computed from. ``job.write(proposals)`` writes proposals as one undo
step and refuses one whose section changed since its digest.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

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
from langslice.library.caller import SCRIPT_CALLER, script_provenance
from langslice.library.section import AffineView, Section, affine_view, section_of
from langslice.tools.stale import section_inputs

if TYPE_CHECKING:
    from langslice.core.fits.deformation import Grid
    from langslice.core.stack.section import Section as SectionRecord
    from langslice.library.picture import Picture
    from langslice.library.section import Reach
    from langslice.tools.changing.warps import MappedWarp


@dataclass(frozen=True)
class Stored:
    """What a :class:`Proposal` holds as the job would store it: the
    in-plane ``transform``, and the deformation as a record not saved yet
    (``warp``); each None when the proposal has none."""

    transform: StoredAffine | None = None
    warp: MappedWarp | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Proposal:
    """One section's position, in-plane transform or deformation as LangSlice
    would store it, not written (``job.write([proposal])`` writes it).

    A section makes its proposals: ``section.placed_at(position_mm)``,
    ``section.transform_from(matrix)``, ``section.deformation_from(native_xy)``
    ``section.proposal_from(result)`` and the engines of :mod:`langslice.engines`
    (``langslice.register(section, method)``).

    Attributes
    ----------
    id
        The section's filename.
    digest
        The digest of the section the proposal was computed from: the
        ``FitFrame.digest`` it was made with, else the section as it stood
        when the proposal was made. A write refuses the proposal
        (``STALE_INPUT``) when the section has changed since.
    position_mm
        The position proposed, atlas millimetres from the anterior edge; None
        when the proposal moves nothing along the slicing axis.
    at_position_mm, at_angles
        A candidate plane the proposal is drawn and read at (:meth:`at`),
        millimetres and ``(pitch_deg, yaw_deg)``; None for the section's own.
        A write writes the position too (``job.write``).

    stored
        The transform and the deformation as the job would store them:
        LangSlice's own records, which a write and a picture read. A script
        reads :attr:`transform` and :attr:`deformation`.

    :attr:`transform` and :attr:`deformation` give what the proposal holds
    as a section gives its own (``section.affine``, ``section.deformation``).
    """

    id: str
    digest: str
    _at: Reach = field(repr=False, compare=False)
    position_mm: float | None = None
    stored: Stored = field(default_factory=lambda: Stored(), repr=False)
    at_position_mm: float | None = None
    at_angles: tuple[float, float] | None = None
    _native_xy: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def reach(self) -> Reach:
        """How the proposal reaches the job its section belongs to."""
        return self._at

    @property
    def section(self) -> Section:
        """The section the proposal is for, as it stands now."""
        return section_of(self._at, self._at.records.get(self.id))

    @property
    def native_xy_held(self) -> np.ndarray | None:
        """The pixel map a deformation proposal was made from, as kept; None
        for one that keeps none."""
        return self._native_xy

    @property
    def transform(self) -> AffineView | None:
        """The in-plane transform proposed, as ``section.affine`` gives a
        section's: its ``params`` (the six normalized numbers), ``knobs``,
        ``mirrored``, ``note`` and, from a native fit, the ``fit`` it ran at;
        None without one."""
        return None if self.stored.transform is None else affine_view(self.stored.transform)

    @property
    def deformation(self) -> dict[str, Any] | None:
        """The deformation proposed, as ``section.deformation`` will give it
        once written: its ``key`` and its one step (``steps``); its numbers
        are :attr:`summary` and its pixel map :attr:`map`. None without
        one."""
        if self.stored.warp is None:
            return None
        return {"key": self.stored.warp.key, "steps": [copy.deepcopy(dict(self.stored.warp.step))]}

    @property
    def summary(self) -> dict[str, Any]:
        """The deformation's numbers (``displacement_mm`` max and median over
        the placed atlas footprint, in millimetres, ``fold_fraction``,
        ``flags``); empty without a deformation."""
        return {} if self.stored.warp is None else copy.deepcopy(self.stored.warp.numbers)

    @property
    def inverse_consistency_mm(self) -> dict[str, float]:
        """How far the deformation and the inverse LangSlice computed for it
        disagree, in millimetres (``max``, ``median``); empty without a
        deformation."""
        if self.stored.warp is None:
            return {}
        held = self.stored.warp.record.diagnostics.get("inverse_consistency_mm") or {}
        return {name: round(float(value), 4) for name, value in held.items()}

    @property
    def meta(self) -> dict[str, Any]:
        """The facts the engine or script that made the deformation recorded
        with it (an engine's own are named in its docstring, such as
        ``off_plane_um``); empty without a deformation or without any."""
        if self.stored.warp is None:
            return {}
        held = self.stored.warp.record.provenance.get("script")
        if held is None:
            return {}
        return copy.deepcopy(dict(held.get("meta") or {}))

    @property
    def note(self) -> str:
        """The note the proposal's transform or deformation carries."""
        if self.stored.warp is not None:
            return str(self.stored.warp.step.get("note") or "")
        return "" if self.stored.transform is None else str(self.stored.transform.note or "")

    def at(
        self, *, position_mm: float | None = None, angles: Sequence[float] | None = None
    ) -> Proposal:
        """The proposal at a candidate plane: *position_mm* and/or *angles*
        ``(pitch_deg, yaw_deg)``, which :attr:`matrix`, :attr:`map` and
        :meth:`picture` then use in place of the section's own. A write
        writes that position and those angles for the section too, so what
        is written is what the picture showed."""
        if self.stored.warp is not None:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "a deformation holds on the plane it was made on: make it at a candidate "
                "plane with section.deformation_from(..., position_mm=, angles=)",
            )
        return replace(
            self,
            at_position_mm=self.at_position_mm if position_mm is None else float(position_mm),
            at_angles=self.at_angles if angles is None else (float(angles[0]), float(angles[1])),
        )

    @property
    def plane_mm(self) -> float | None:
        """The position the proposal is drawn at: its candidate plane's, else
        the one it proposes; None for the section's own."""
        return self.position_mm if self.at_position_mm is None else self.at_position_mm

    @property
    def matrix(self) -> np.ndarray:
        """The section's linear placement under the proposal, as the 2x3 map
        from fit-grid pixels (``FitFrame.image``) to native atlas pixels: the
        form ``section.transform_from`` takes, and what
        ``FitFrame.native_xy(matrix)`` takes to put the atlas on the section's
        grid. It holds at the candidate plane (:meth:`at`), else at the
        position proposed, else at the section's own, with the transform
        proposed (else the section's), and is worked out when read."""
        reach = self._at
        record = reach.records.get(self.id)
        held = self.stored.transform or record.transform
        params = list(IDENTITY_PARAMS) if held is None else [float(v) for v in held.params]
        return placement_matrix(
            reach, record, params, position_mm=self.plane_mm, angles=self.at_angles
        )

    @property
    def map(self) -> np.ndarray:
        """``(H, W, 2)`` float: the native atlas pixel ``[x, y]`` under each
        fit-grid pixel centre with the proposal applied. A deformation's whole
        map (placement and deformation composed, the array
        ``section.deformation_from`` took); otherwise :attr:`matrix` over the
        fit grid."""
        if self._native_xy is not None:
            return np.asarray(self._native_xy, dtype=np.float64)
        reach = self._at
        width, height = reach.grids.of(reach.records.get(self.id)).image.size
        to_native = self.matrix
        y, x = np.mgrid[0:height, 0:width].astype(np.float64)
        return np.stack(
            [
                to_native[0, 0] * x + to_native[0, 1] * y + to_native[0, 2],
                to_native[1, 0] * x + to_native[1, 1] * y + to_native[1, 2],
            ],
            axis=-1,
        )

    def picture(self, *, resolution: int | None = None) -> Picture:
        """The overlay ``look`` draws of the section with the proposal applied
        (``section.overlay(proposal)``): nothing is saved or written."""
        from langslice.library.pictures import overlay_picture

        return overlay_picture(self._at, self.id, self, resolution)


def drawn_reference(warp: MappedWarp) -> DeformationRef:
    """Return the deformation a section holds while a proposal's *warp* is
    drawn: its key, the linear placement it sits on and its one step, with no
    record folder since it is not saved."""
    return DeformationRef(key=warp.key, linear_key=warp.linear_key, steps=(dict(warp.step),))


DEGENERATE_DET = 1e-9


def is_invertible(matrix: Any) -> bool:
    """Whether the 2x2 or 3x3 *matrix* is finite and has a determinant
    (of its 2x2 block) of at least :data:`DEGENERATE_DET`."""
    m = np.asarray(matrix, dtype=np.float64)
    return bool(np.isfinite(m).all() and abs(np.linalg.det(m[:2, :2])) >= DEGENERATE_DET)


def digest_now(reach: Reach, record: SectionRecord) -> str:
    """The digest of *record* as it stands: its placement, images, damage
    marks and deformation (:func:`langslice.tools.stale.section_inputs`)."""
    return section_inputs(reach.run.state, record, deformation=True)


def is_stale(reach: Reach, proposal: Proposal) -> bool:
    """Whether *proposal*'s section changed since its digest was taken: the
    digest is neither the section's with its deformation nor without it."""
    record = reach.run.state.by_id(proposal.id)
    if record is None:
        return False
    state = reach.run.state
    now = {section_inputs(state, record, deformation=flag) for flag in (False, True)}
    return proposal.digest not in now


def position_proposal(reach: Reach, record: SectionRecord, position_mm: float) -> Proposal:
    """*record* placed at *position_mm*, as a proposal."""
    value = float(position_mm)
    if not np.isfinite(value):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "position_mm must be finite")
    return Proposal(id=record.id, digest=digest_now(reach, record), _at=reach, position_mm=value)


def placement_matrix(
    reach: Reach,
    record: SectionRecord,
    params: Sequence[float],
    *,
    position_mm: float | None = None,
    angles: Sequence[float] | None = None,
) -> np.ndarray:
    """The six normalized numbers *params* as the 2x3 map from *record*'s
    fit-grid pixels to native atlas pixels, at its plane or at a candidate
    *position_mm* and *angles* ``(pitch_deg, yaw_deg)``. ``RefusedError``
    ``PRECONDITION`` when the section cannot be placed."""
    from langslice.core.fits import deformation

    state = reach.run.state
    if position_mm is not None or angles is not None:
        state = copy.deepcopy(state)
        held = state.by_id(record.id)
        assert held is not None
        if position_mm is not None:
            held.position_mm = float(position_mm)
        if angles is not None:
            held.angles = (float(angles[0]), float(angles[1]))
        held.deformation = None
        record = held
    try:
        grid = deformation.fit_grid(
            state, reach.run.workspace, record, params=[float(v) for v in params]
        )
    except ValueError as exc:
        raise RefusedError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
    placed = np.asarray(grid.placement.atlas_to_section, dtype=np.float64)
    return np.linalg.inv(placed)[:2]


def matrix_proposal(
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
) -> Proposal:
    """The 2x3 map *matrix* (fit-grid pixels to native atlas pixels) as the
    transform LangSlice stores: a refinement of the section's current
    placement exactly as an Elastix fit is. With *position_mm* and/or
    *angles*, the map holds at that candidate plane: it is read there (the
    native grid's calibration changes with the cutting angles) and the
    proposal is held there (:meth:`Proposal.at`). ``RefusedError`` ``BAD_ARGUMENT``
    for a map that is not six finite numbers or is degenerate. *fit* is
    the record a registration keeps of how it ran."""
    grid = (
        reach.grids.of(record)
        if position_mm is None and angles is None
        else _grid_at(reach, record, position_mm, angles)
    )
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
            "matrix is the 2x3 or 3x3 map from fit-grid pixels to native atlas pixels",
        )
    if not is_invertible(m):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "the map is degenerate or not finite")
    step = np.asarray(grid.placement.atlas_to_section, dtype=np.float64) @ m
    params = cast("Grid", grid).params_after(IDENTITY_PARAMS, step)
    made = params_proposal(reach, record, params, note=note, images=images, digest=digest, fit=fit)
    if position_mm is None and angles is None:
        return made
    return made.at(position_mm=position_mm, angles=angles)


def _grid_at(
    reach: Reach,
    record: SectionRecord,
    position_mm: float | None,
    angles: Sequence[float] | None,
) -> Any:
    """The fit grid of *record* with no in-plane transform at a candidate
    plane; ``PRECONDITION`` when the section cannot have one there."""
    from langslice.core.fits import deformation

    state = copy.deepcopy(reach.run.state)
    held = state.by_id(record.id)
    assert held is not None
    if position_mm is not None:
        held.position_mm = float(position_mm)
    if angles is not None:
        held.angles = (float(angles[0]), float(angles[1]))
    held.deformation = None
    try:
        return deformation.fit_grid(state, reach.run.workspace, held, params=list(IDENTITY_PARAMS))
    except ValueError as exc:
        raise RefusedError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc


def params_proposal(
    reach: Reach,
    record: SectionRecord,
    params: Sequence[float],
    *,
    note: str = "",
    images: Sequence[str] = (),
    digest: str | None = None,
    fit: Mapping[str, Any] | None = None,
) -> Proposal:
    """The six normalized numbers *params* (``[a, b, tx, c, d, ty]``, on the
    section as its orientation sets it) as the transform LangSlice stores:
    with the knobs about the section's stored pivot (else the canvas centre),
    its calibration, whether it mirrors the section, and the section images
    the method read (*images*). *fit* is the block a native fit's record keeps
    of its settings."""
    from langslice.core.fits.affine import calibrate, physical_params
    from langslice.core.geometry.affine import decompose_affine, denormalized_affine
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
    knobs_now = None if record.transform is None else record.transform.physical
    held_pivot = None if knobs_now is None else knobs_now.pivot
    pivot = (float(held_pivot[0]), float(held_pivot[1])) if held_pivot else (0.5, 0.5)
    knobs = physical_params(
        on_canvas, pivot=(canvas_w * pivot[0], canvas_h * pivot[1]), um_per_px=um_per_px
    )
    scale = round(float(um_per_px), 4)
    affine = StoredAffine(
        kind=SCRIPT_CALLER,
        params=tuple(values),
        physical=PhysicalAffine(
            rotation_deg=knobs["rotation_deg"],
            scale_x=knobs["scale_x"],
            scale_y=knobs["scale_y"],
            translate_x_mm=knobs["translate_x_mm"],
            translate_y_mm=knobs["translate_y_mm"],
            shear=knobs["shear"],
            pivot=pivot,
        ),
        calibration=Calibration(section_um_per_px=scale, source=source),
        mirrored=bool(decompose_affine(values)["mirrored"]),
        note=str(note or "").strip(),
        fit_images=fit_images_read(images),
    )
    if fit is not None:
        affine = StoredAffine.from_json({**affine.to_json(), "fit": dict(fit)})
    return Proposal(
        id=record.id,
        digest=digest_now(reach, record) if digest is None else str(digest),
        _at=reach,
        stored=Stored(transform=affine),
    )


def map_proposal(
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
) -> Proposal:
    """The full map *native_xy* (each fit-grid pixel centre's native atlas
    pixel) as the deformation LangSlice stores, the residual over the
    section's current linear placement, or its placement moved to the
    candidate plane *position_mm* / *angles*, with an inverse LangSlice
    computes (``Section.deformation_from`` says what each argument is)."""
    import json

    from langslice.tools.changing import warps

    call = reach.call
    call.begin()
    try:
        plain_meta = to_jsonable(dict(meta or {}), strict=True)
        json.dumps(plain_meta)
    except (TypeError, ValueError) as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"meta is JSON values: {exc}") from exc
    text = str(note or "").strip()
    given = to_jsonable(dict(provenance or {}), strict=True)
    fitted_with = to_jsonable(dict(settings or {}), strict=True)
    engine = to_jsonable(dict(engine_settings or {}), strict=True)
    taken = digest_now(reach, record) if digest is None else str(digest)
    warp = warps.warp_from_map(
        reach.run.job,
        reach.run.workspace,
        record.id,
        native_xy,
        method=SCRIPT_CALLER,
        step={"note": text} if text else {},
        provenance={
            **script_provenance(call.id, text, plain_meta),
            "input": "full map: fit-grid pixel centres to native atlas pixels",
            **given,
        },
        weights=weights,
        start=str(start),
        settings=fitted_with or None,
        engine_settings=engine,
        engine_version=str(engine_version or ""),
        position_mm=position_mm,
        angles=angles,
    )
    return Proposal(
        id=record.id,
        digest=taken,
        _at=reach,
        position_mm=None if position_mm is None else float(position_mm),
        stored=Stored(warp=warp),
        at_position_mm=None if position_mm is None else float(position_mm),
        at_angles=None if angles is None else (float(angles[0]), float(angles[1])),
        _native_xy=np.asarray(native_xy),
    )
