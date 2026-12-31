"""What a host supplies for a job: its inputs, applied to a new stack."""

from __future__ import annotations

import os
from typing import cast

from langslice.core.refusal import RefusedError
from langslice.core.sections.damage import (
    checked_entries,
    normalized_entries,
    side_pair_refusal,
)
from langslice.core.stack.section import INPUT, SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.job.settings.spec import JobSpec, read_inputs


def host_damaged_ids(spec: JobSpec) -> set[str]:
    """Sections the host gave a damage note (``inputs.damaged``), kept first in ``damage_note``."""
    return spec.inputs.named("damaged")


def _section(state: Stack, key: str, name: str) -> SectionRecord:
    """The section *name* of ``inputs.<key>``; ``ValueError`` for one not here."""
    section = state.by_id(name)
    if section is None:
        raise ValueError(f"inputs.{key} names an unknown section: {name!r}")
    return section


def apply_host_inputs(state: Stack, spec: JobSpec) -> None:
    """Write the host's answers (:class:`Inputs`) to a new stack.

    Anything the host supplies is applied, as a starting point even for a task that is on. An
    order sorts the sections it names first onto the stack's positions; a section the
    per-section angles do not name keeps the flat plane; an orientation part left out stays as
    it is; damage marks are normalized as ``mark_damage`` stores them. A ``damaged`` note
    becomes the section's ``damage_note`` (shown in status, so the agent can mark the regions
    it names), stays first in it and does not make the section damaged. What is not supplied
    starts at its "none": the flat plane, no flip and no turn, no transform, no deformation.
    """
    inputs = spec.inputs
    if inputs.order:
        _apply_order(state, inputs.order)
    for name, mm in (inputs.positions or {}).items():
        record = _section(state, "positions", name)
        record.position_mm, record.position_source = float(mm), INPUT
    if inputs.positions:
        state.notes.append(f"inputs: {len(inputs.positions)} position(s) set by the host")
    stack = inputs.stack_angles()
    if stack is not None:
        state.set_angles((stack.pitch, stack.yaw))
        state.notes.append(
            f"inputs: cutting angles set by the host (pitch {stack.pitch:.2f}, yaw {stack.yaw:.2f})"
        )
    for name, angles in inputs.section_angles().items():
        _section(state, "angles", name).angles = (angles.pitch, angles.yaw)
    if inputs.section_angles():
        state.notes.append(
            f"inputs: cutting angles of {len(inputs.section_angles())} section(s) set by the host"
        )
    for name, turn in (inputs.orientation or {}).items():
        record = _section(state, "orientation", name)
        if turn.flip is not None:
            record.flip = turn.flip
        if turn.rotation_deg is not None:
            record.rotation_deg = turn.rotation_deg
    if inputs.orientation:
        state.notes.append(f"inputs: {len(inputs.orientation)} orientation(s) set by the host")
    for name, affine in (inputs.transforms or {}).items():
        _section(state, "transforms", name).transform = affine.model_copy(deep=True)
    if inputs.transforms:
        state.notes.append(f"inputs: {len(inputs.transforms)} transform(s) set by the host")
    marks = inputs.damaged_regions or {}
    for name, regions in marks.items():
        _section(state, "damaged_regions", name).damaged_regions = normalized_entries(regions)
    if marks:
        state.notes.append(f"inputs: damage regions of {len(marks)} section(s) from the host")
    for name, note in (inputs.damaged or {}).items():
        _section(state, "damaged", name).damage_note = note
    if inputs.damaged:
        state.notes.append(f"inputs: {len(inputs.damaged)} damage note(s) from the host")


def _apply_order(state: Stack, order: list[str]) -> None:
    known = [state.by_id(name) for name in order]
    missing = [name for name, hit in zip(order, known, strict=True) if hit is None]
    if missing:
        raise ValueError(f"inputs.order names sections that are not here: {missing}")
    tail = [s for s in state.in_order() if s.id not in set(order)]
    spacing = sorted(record.position_mm for record in state.slices)
    for index, record in enumerate([r for r in known if r is not None] + tail):
        record.index_corrected = index
        record.position_mm = spacing[index]
    state.notes.append(f"inputs: order set by the host ({len(order)} sections)")


def check_damaged_regions(state: Stack, spec: JobSpec, workspace: Workspace) -> None:
    """Check the host's damage marks against the atlas and the placements.

    Every entry of ``inputs.damaged_regions`` must name a region of the atlas, and a
    side one the section's placement has, as ``mark_damage`` checks the agent's (a
    section without a usable placement is not checked for sides). ``ValueError`` naming
    the section and what is wrong with its marks.
    """
    marks = spec.inputs.damaged_regions or {}
    atlas = cast("object", workspace.atlas)
    for name, regions in marks.items():
        record = _section(state, "damaged_regions", name)
        where = f"inputs.damaged_regions[{name!r}]"
        try:
            names = checked_entries(atlas, regions, state.plane)
        except RefusedError as refusal:
            raise ValueError(f"{where}: {refusal.message}") from None
        refusal = side_pair_refusal(state, workspace, record, names)
        if refusal is not None:
            raise ValueError(f"{where}: {refusal.message}")


class InputsChanged(ValueError):
    """A job folder's state was made from other supplied inputs than the spec opening it."""


START_FRESH = (
    "start a fresh job instead (`--no-resume` on the command line, resume=False in a spec)"
)


def changed_inputs(saved_spec: object, spec: JobSpec) -> list[str]:
    """The ``inputs`` keys whose values differ between the saved spec *saved_spec* and *spec*
    (every key the new spec gives, when the saved ones no longer read)."""
    if not isinstance(saved_spec, dict) or "inputs" not in saved_spec:
        return []
    saved = cast("dict[str, object]", saved_spec).get("inputs")
    new = spec.inputs.to_json()
    try:
        old = read_inputs(cast("dict[str, object]", saved or {})).to_json()
    except ValueError:
        return sorted(new)
    return sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key))


def inputs_changed(folder: str | os.PathLike[str], changed: list[str]) -> InputsChanged:
    """The refusal for resuming the job in *folder* with other *changed* inputs."""
    return InputsChanged(
        f"The job in {folder} was made from other supplied inputs "
        f"({', '.join(changed)} differ); resuming it would ignore the new "
        f"ones. Open it with the inputs it was made from, or {START_FRESH}."
    )
