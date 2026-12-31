"""Deformations a script makes, as records and as writes."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.geometry.linear_placement import digest
from langslice.core.jsonable import to_jsonable
from langslice.core.maps.section_maps import SectionFrame, section_frame
from langslice.core.refusal import RefusedError
from langslice.core.stack import record_build, record_store
from langslice.core.stack.deformable_record import DeformableRecord
from langslice.core.stack.deformation import FIT_STARTS, FitSummary, Step
from langslice.core.stack.record_store import PUT_BACK
from langslice.core.stack.stack import named_section, unknown_sections
from langslice.job.stale import stale_refusal
from langslice.runtime.machine import io_threads

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


def trial_placement(
    state: Stack,
    record: SectionRecord,
    position_mm: float | None,
    angles: tuple[float, float] | None,
) -> tuple[Stack, SectionRecord]:
    """Copies of *state* and *record* with the section at a candidate plane, deformation dropped."""
    moved = record.model_copy(
        update={
            "position_mm": record.position_mm if position_mm is None else float(position_mm),
            "angles": record.angles if angles is None else (float(angles[0]), float(angles[1])),
            "deformation": None,
        }
    )
    trial = state.model_copy(
        update={"slices": [moved if item.id == record.id else item for item in state.slices]}
    )
    return trial, moved


@dataclass(frozen=True)
class MappedWarp:
    """A deformation made elsewhere, as a record not written yet (:func:`warp_from_map`)."""

    id: str
    key: str
    linear_key: str
    record: DeformableRecord
    step: Step
    numbers: FitSummary
    parent_key: str | None = None


def warp_from_map(
    job: Job,
    workspace: Workspace,
    section: object,
    native_xy: Any,
    *,
    method: str,
    step: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    weights: Any = None,
    start: str = "linear",
    settings: Mapping[str, Any] | None = None,
    engine_settings: Mapping[str, Any] | None = None,
    engine_version: str = "",
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    inverse_xy: Any = None,
    initial_xy: Any = None,
) -> MappedWarp:
    """The section's deformation from a full map made elsewhere, not written.

    *native_xy* is a float ``(H, W, 2)`` array: for each pixel centre of the section's fixed image
    grid (:class:`~langslice.core.maps.section_maps.SectionFrame`; ``(W, H)`` its size), the native
    atlas-plane pixel ``(x, y)`` it corresponds to, linear placement and deformation together.
    It becomes a record as every applied deformation is stored: the residual over the section's
    current linear placement. *start* ``linear``: built on nothing the section held before;
    ``current``: the map was made on top of the section's deformation, so that record is its
    parent and its steps are kept before its own. *method* names the record's engine and the
    step's ``method``; *settings* (by the tool's names) are the step's ``settings``;
    *engine_settings* (in the engine's own units), *engine_version* and *provenance* go into
    the record's facts; *step*'s ``note`` is the step's note. *weights* is the weighting the
    engine estimated, a float ``(H, W)`` array on the fixed image grid in [0, 1] (None when it
    estimated none), checked and part of the record's key. With
    *position_mm* and/or *angles* ``(pitch_deg, yaw_deg)`` the map is on that candidate plane
    (:func:`trial_placement`, *start* ``linear`` only) and is written only once the section is
    at that plane.

    *inverse_xy* is the map's inverse when the method that made it has one, an ``(H, W, 2)``
    array of fixed image grid points: for each pixel centre, the point the map carries to the
    native atlas pixel the linear placement puts at that centre; without it LangSlice inverts the
    map itself. *initial_xy* (a map like *native_xy*) is what the map was built on: the record's
    DISPLACEMENT_OUTSIZED counts only what *native_xy* adds to it; with *start* ``current`` and
    no *initial_xy* it counts what the map adds to the section's deformation. The record's
    flags leave out the section's marked damage (:func:`damage_on_plane`).

    Refused (nothing built): no such section; no position or usable transform, or ``current``
    on a section that holds no deformation; a map not a finite float array of the grid's shape
    with two channels, bad *weights* or a bad *start*; a record that cannot be written.
    """
    state = job.state
    record = named_section(state, section)
    if start not in FIT_STARTS:
        raise RefusedError(message="start is 'linear' or 'current'.")
    if position_mm is not None or angles is not None:
        if start != "linear":
            raise RefusedError(
                message="a map on a candidate plane is built from the linear placement: "
                "start is 'linear'.",
            )
        state, record = trial_placement(state, record, position_mm, angles)
    try:
        if record.transform is None:
            raise ValueError(workspace.settings.missing_transform)
        frame = section_frame(state, workspace, record)
    except (ValueError, OSError) as exc:
        raise RefusedError(message=f"{record.id}: {exc}") from exc
    previous: DeformableRecord | None = None
    if start == "current":
        try:
            previous = job.deformations.current(state, record)
        except ValueError as exc:
            raise RefusedError(
                message=f"{record.id}: {exc} {PUT_BACK}",
            ) from exc
        if previous is None:
            raise RefusedError(
                message=f"{record.id} holds no deformation to build on: start is 'linear'.",
            )
    parent_key = record.deformation_key if previous is not None else None
    array = checked_map(record.id, native_xy, frame.fixed_size)
    stored_weights = checked_weights(record.id, weights, frame.fixed_size)
    linear = record_store.linear_key(state, record)
    array = np.ascontiguousarray(array, dtype=np.float64)
    inverse = None
    if inverse_xy is not None:
        inverse = checked_map(record.id, inverse_xy, frame.fixed_size, "the inverse")
    base_field_mm = None
    if initial_xy is not None:
        initial = checked_map(record.id, initial_xy, frame.fixed_size, "the initial map")
        base_field_mm = record_build.residual_mm(frame, initial)
    elif previous is not None and previous.field_mm.shape == array.shape:
        base_field_mm = np.asarray(previous.field_mm, dtype=np.float32)
    key = digest(
        {
            "method": method,
            "linear": linear,
            "map": hashlib.sha256(array.tobytes()).hexdigest(),
            **({"parent": parent_key} if parent_key else {}),
            **(
                {"weights": hashlib.sha256(stored_weights.tobytes()).hexdigest()}
                if stored_weights is not None
                else {}
            ),
        }
    )
    facts = to_jsonable(
        {
            "tool": method,
            "section_id": frame.section_id,
            "linear_key": linear,
            "start": start,
            "settings": dict(settings or {}),
            "engine_settings": dict(engine_settings or {}),
            "engine_version": str(engine_version),
            **(provenance or {}),
        }
    )
    outcome = record_build.record_from_map(
        workspace.atlas,
        frame,
        array,
        method=method,
        facts=facts,
        inverse_xy=inverse,
        base_field_mm=base_field_mm,
        damage=damage_on_plane(state, workspace, record, frame),
    )
    given = dict(step or {})
    return MappedWarp(
        id=record.id,
        key=key,
        linear_key=linear,
        record=outcome,
        step=Step(
            method=method,
            start="current" if start == "current" else "linear",
            settings=to_jsonable(dict(settings or {})),
            note=str(given.get("note") or ""),
        ),
        numbers=record_store.summary(outcome, previous),
        parent_key=parent_key,
    )


def checked_map(
    section_id: str, native_xy: object, size: tuple[int, int], what: str = "the map"
) -> np.ndarray:
    """The map as an array; refused unless finite floats of the grid's ``(H, W, 2)``."""
    width, height = size
    array = np.asarray(native_xy)
    if not np.issubdtype(array.dtype, np.floating):
        raise RefusedError(
            message=f"{section_id}: {what} is a float array, not {array.dtype}.",
        )
    if array.shape != (height, width, 2):
        raise RefusedError(
            message=f"{section_id}: {what} is (H, W, 2) = "
            f"({height}, {width}, 2) on the fixed image grid; got {array.shape}.",
            expected_shape=[height, width, 2],
        )
    if not np.isfinite(array).all():
        raise RefusedError(
            message=f"{section_id}: {what} has values that are not finite.",
        )
    return array


def damage_on_plane(
    state: Stack, workspace: Workspace, record: SectionRecord, frame: SectionFrame
) -> np.ndarray | None:
    """The section's marked damage (``mark_damage``: its regions, their sides applied as
    :func:`~langslice.job.masks.damage_mask` reads them) on the native atlas plane of
    *frame*, bool; None while nothing is marked."""
    from langslice.core.atlas.regions import RegionSet
    from langslice.core.atlas.sampling import ANNOTATION
    from langslice.core.geometry.affine import IDENTITY_PARAMS
    from langslice.core.sections.damage import exclusions
    from langslice.core.stack.affine import StoredAffine

    _, marked = exclusions(record)
    if not marked:
        return None
    lost = RegionSet.of(workspace.atlas, marked)
    unturned = record.model_copy(
        update={"transform": StoredAffine(params=IDENTITY_PARAMS), "deformation": None}
    )
    identity = section_frame(state, workspace, unturned)
    planes = frame.placement.on(workspace.atlas)
    labels = np.asarray(planes.sample(ANNOTATION, order=0)).reshape(planes.grid_shape)
    to_fit = identity.placement.plane_to_pixels(identity.spacing_mm)
    return np.asarray(lost.mask(labels, lost.sides_on(planes, to_fit)), dtype=bool)


def checked_weights(section_id: str, weights: object, size: tuple[int, int]) -> np.ndarray | None:
    """Return the engine's weights as stored (float16 in [0, 1])."""
    if weights is None:
        return None
    width, height = size
    given = np.asarray(weights)
    if given.shape != (height, width) or not np.isfinite(given.astype(np.float64)).all():
        raise RefusedError(
            message=f"{section_id}: weights are a finite (H, W) = "
            f"({height}, {width}) array on the fixed image grid; got {given.shape}.",
            expected_shape=[height, width],
        )
    return np.clip(given.astype(np.float32), 0.0, 1.0).astype(np.float16)


@dataclass(frozen=True)
class WarpApplied:
    """One warp's answer from :func:`apply_warps`: written, or why not."""

    id: str
    refusal: RefusedError | None = None
    numbers: FitSummary | None = None


@dataclass(frozen=True)
class WarpsApplied:
    """What :func:`apply_warps` did: one :class:`WarpApplied` per warp, and the sections written."""

    rows: list[WarpApplied] = field(default_factory=list[WarpApplied])
    written: list[str] = field(default_factory=list)


def _still_holds(job: Job, record: SectionRecord, warp: MappedWarp) -> bool:
    """Whether *record* still has the linear placement, and any parent deformation, *warp* was
    built on."""
    return record_store.linear_key(job.state, record) == warp.linear_key and (
        warp.parent_key is None or record.deformation_key == warp.parent_key
    )


def _saved(job: Job, warp: MappedWarp) -> Path:
    """Keep and save *warp*'s record in its section's folder; the folder it is in."""
    job.deformations.put(warp.key, warp.record)
    return job.deformations.save(warp.id, warp.key, warp.record)


def _saved_together(job: Job, warps: Sequence[MappedWarp]) -> dict[int, Future[Path]]:
    """:func:`_saved` for each warp that can be written, at once on as many threads as the machine
    opens images on, by its place in *warps*. A section named twice is left to be saved in turn:
    whether its second warp still holds depends on the first."""
    named = Counter(warp.id for warp in warps)
    able: list[int] = []
    for at, warp in enumerate(warps):
        record = job.state.by_id(warp.id)
        if record is not None and named[warp.id] == 1 and _still_holds(job, record, warp):
            able.append(at)
    at_once = min(len(able), io_threads())
    if at_once <= 1:
        return {}
    with ThreadPoolExecutor(at_once, thread_name_prefix="save-warp") as pool:
        return {at: pool.submit(_saved, job, warps[at]) for at in able}


def apply_warps(job: Job, warps: Sequence[MappedWarp]) -> WarpsApplied:
    """Write each warp as its section's deformation: ONE write.

    Per warp, in the job's write block: one whose linear placement is no longer the one it
    was built on, or (``parent_key``) whose parent deformation the section no longer holds, is
    refused as stale; otherwise the record is saved in the section's folder and the section's
    ``deformation`` names it, as an applied fit's does. A warp built on the linear placement
    replaces what the section held; one built on its deformation keeps that deformation's steps
    before its own. The records are saved on threads.
    """
    rows: list[WarpApplied] = []
    written: list[str] = []
    with job.writing():
        folders = _saved_together(job, warps)
        for at, warp in enumerate(warps):
            record = job.state.by_id(warp.id)
            if record is None:
                unknown = unknown_sections(job.state, [warp.id])
                rows.append(WarpApplied(warp.id, refusal=unknown))
                continue
            held = record.deformation
            if not _still_holds(job, record, warp):
                rows.append(WarpApplied(record.id, refusal=stale_refusal()))
                continue
            try:
                if at in folders:
                    folders[at].result()
                else:
                    _saved(job, warp)
            except (OSError, ValueError) as exc:
                failed = RefusedError(message=str(exc))
                rows.append(WarpApplied(record.id, refusal=failed))
                continue
            record.deformation = record_store.reference(
                warp.key,
                warp.linear_key,
                warp.record,
                warp.step,
                warp.numbers,
                previous=held if warp.parent_key is not None else None,
            )
            written.append(record.id)
            rows.append(WarpApplied(record.id, numbers=warp.numbers))
        if written:
            job.commit()
    return WarpsApplied(rows=rows, written=written)
