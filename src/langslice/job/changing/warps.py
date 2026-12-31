"""Displacement fields a script or a method makes, as records and as writes."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.linear_placement import digest
from langslice.core.jsonable import to_jsonable
from langslice.core.maps.section_maps import SectionFrame, section_frame
from langslice.core.refusal import RefusedError
from langslice.core.stack import record_build, record_store
from langslice.core.stack.deformable_record import DeformableRecord
from langslice.core.stack.deformation import FitSummary, Step
from langslice.core.stack.record_store import PUT_BACK
from langslice.job.registration import SCRIPT_KIND, FieldFit, is_current, stale_refusal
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
    """A displacement field as the record LangSlice stores, not written (:func:`field_record`):
    *linear_key* and *parent_key* are the placement and deformation it was built on."""

    id: str
    key: str
    linear_key: str
    record: DeformableRecord
    step: Step
    numbers: FitSummary
    parent_key: str | None = None


def field_record(fit: FieldFit) -> MappedWarp:
    """*fit* as the record of the section's deformation: the residual over its current linear
    placement (at the fit's candidate plane), with its inverse (*inverse_xy*, else LangSlice's
    inversion). The record's DISPLACEMENT_OUTSIZED counts what *initial_xy* (else, made on
    ``current``, the section's deformation) leaves out; its flags leave out marked damage.
    Refused when the section changed since the fit was made, or the record cannot be built."""
    reach = fit.reach
    job, workspace = reach.run.job, reach.run.workspace
    state = reach.run.state
    record = state.by_id(fit.id)
    if record is None or not is_current(fit, state):
        raise stale_refusal()
    if fit.position_mm is not None or fit.angles is not None:
        state, record = trial_placement(state, record, fit.position_mm, fit.angles)
    try:
        frame = section_frame(state, workspace, record)
        previous = job.deformations.current(state, record) if fit.start == "current" else None
    except (ValueError, OSError) as exc:
        raise RefusedError(f"{record.id}: {exc} {PUT_BACK}") from exc
    if fit.start == "current" and previous is None:
        raise RefusedError(f"{record.id} holds no deformation to build on: start is 'linear'.")
    linear = record_store.linear_key(state, record)
    native = np.ascontiguousarray(fit.native_xy, dtype=np.float64)
    if fit.initial_xy is not None:
        base_field_mm = record_build.residual_mm(frame, fit.initial_xy)
    elif previous is not None and previous.field_mm.shape == native.shape:
        base_field_mm = np.asarray(previous.field_mm, dtype=np.float32)
    else:
        base_field_mm = None
    made_by = asdict(fit.fit) if fit.fit is not None else {}
    key = digest(
        {
            "method": SCRIPT_KIND,
            "linear": linear,
            "map": hashlib.sha256(native.tobytes()).hexdigest(),
            **({"parent": fit.parent} if fit.parent else {}),
        }
    )
    facts = to_jsonable(
        {
            "tool": SCRIPT_KIND,
            "section_id": frame.section_id,
            "linear_key": linear,
            "start": fit.start,
            "note": fit.note,
            "fit": made_by,
        }
    )
    try:
        built = record_build.record_from_map(
            workspace.atlas,
            frame,
            native,
            method=SCRIPT_KIND,
            facts=facts,
            inverse_xy=fit.inverse_xy,
            base_field_mm=base_field_mm,
            damage=damage_on_plane(state, workspace, record, frame),
        )
    except ENGINE_FAILURES as exc:
        raise RefusedError(
            f"{fit.id}: the displacement field could not be stored ({type(exc).__name__}: {exc})",
        ) from exc
    return MappedWarp(
        id=record.id,
        key=key,
        linear_key=linear,
        record=built,
        step=Step(
            method=SCRIPT_KIND, start=fit.start, settings=to_jsonable(made_by), note=fit.note
        ),
        numbers=record_store.summary(built, previous),
        parent_key=fit.parent,
    )


def checked_map(
    section_id: str, native_xy: object, size: tuple[int, int], what: str = "the map"
) -> np.ndarray:
    """The map as an array; refused unless finite floats of the grid's ``(H, W, 2)``."""
    width, height = size
    array = np.asarray(native_xy)
    if not np.issubdtype(array.dtype, np.floating):
        raise RefusedError(f"{section_id}: {what} is a float array, not {array.dtype}.")
    if array.shape != (height, width, 2):
        raise RefusedError(
            f"{section_id}: {what} is (H, W, 2) = ({height}, {width}, 2) on the fixed image "
            f"grid; got {array.shape}.",
            expected_shape=[height, width, 2],
        )
    if not np.isfinite(array).all():
        raise RefusedError(f"{section_id}: {what} has values that are not finite.")
    return array


def damage_on_plane(
    state: Stack, workspace: Workspace, record: SectionRecord, frame: SectionFrame
) -> np.ndarray | None:
    """The section's marked damage on the native atlas plane of *frame*, bool, its sides read
    as :func:`~langslice.job.masks.damage_mask` reads them; None while nothing is marked."""
    from langslice.core.atlas.planes import ANNOTATION
    from langslice.core.atlas.regions import RegionSet
    from langslice.core.geometry.affine import IDENTITY_PARAMS
    from langslice.core.sections.damage import marked_entries
    from langslice.core.stack.affine import StoredAffine

    marked = marked_entries(record)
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


def _still_holds(record: SectionRecord, state: Stack, warp: MappedWarp) -> bool:
    """Whether *record* still has the placement, and any parent deformation, *warp* was built
    on (a write's moves and transforms land before its fields)."""
    return record_store.linear_key(state, record) == warp.linear_key and (
        warp.parent_key is None or record.deformation_key == warp.parent_key
    )


def _saved(job: Job, warp: MappedWarp) -> Path:
    job.deformations.put(warp.key, warp.record)
    return job.deformations.save(warp.id, warp.key, warp.record)


def _saved_together(job: Job, warps: Sequence[MappedWarp]) -> dict[int, Future[Path]]:
    """Save each warp that can be written on threads, by its place in *warps*; a section named
    twice is saved in turn, since whether its second warp holds depends on the first."""
    named = Counter(warp.id for warp in warps)
    able = [
        at
        for at, warp in enumerate(warps)
        if named[warp.id] == 1
        and (record := job.state.by_id(warp.id)) is not None
        and _still_holds(record, job.state, warp)
    ]
    at_once = min(len(able), io_threads())
    if at_once <= 1:
        return {}
    with ThreadPoolExecutor(at_once, thread_name_prefix="save-warp") as pool:
        return {at: pool.submit(_saved, job, warps[at]) for at in able}


def apply_warps(job: Job, warps: Sequence[MappedWarp]) -> list[FitSummary | RefusedError]:
    """Write each warp as its section's deformation, in one write block: its numbers, or why it
    was not written (the section's placement or parent deformation changed, its record could
    not be saved). A warp made on ``current`` keeps the parent's steps before its own."""
    answers: list[FitSummary | RefusedError] = []
    with job.writing():
        folders = _saved_together(job, warps)
        for at, warp in enumerate(warps):
            record = job.state.by_id(warp.id)
            if record is None or not _still_holds(record, job.state, warp):
                answers.append(stale_refusal())
                continue
            try:
                if at in folders:
                    folders[at].result()
                else:
                    _saved(job, warp)
            except (OSError, ValueError) as exc:
                answers.append(RefusedError(str(exc)))
                continue
            record.deformation = record_store.reference(
                warp.key,
                warp.linear_key,
                warp.record,
                warp.step,
                warp.numbers,
                previous=record.deformation if warp.parent_key is not None else None,
            )
            answers.append(warp.numbers)
        if any(isinstance(answer, FitSummary) for answer in answers):
            job.commit()
    return answers
