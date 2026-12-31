"""What a host supplies for a job: its inputs, applied to a new stack."""

from __future__ import annotations

import os

from pydantic import TypeAdapter, ValidationError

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

START_FRESH = (
    "start a fresh job instead (`--no-resume` on the command line, resume=False in a spec)"
)

_OBJECT: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])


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
    """Write the host's answers to a new stack, as a start even for a task that is on: an
    order sorts the sections it names first onto the stack's positions, an orientation part
    left out stays, damage marks are stored as ``mark_damage`` stores them, and a ``damaged``
    note becomes the section's ``damage_note`` without making it damaged."""
    inputs = spec.inputs
    if inputs.order:
        _apply_order(state, inputs.order)
    for name, mm in (inputs.positions or {}).items():
        record = _section(state, "positions", name)
        record.position_mm, record.position_source = float(mm), INPUT
    stack = inputs.stack_angles()
    if stack is not None:
        state.set_angles((stack.pitch, stack.yaw))
    for name, angles in inputs.section_angles().items():
        _section(state, "angles", name).angles = (angles.pitch, angles.yaw)
    for name, turn in (inputs.orientation or {}).items():
        record = _section(state, "orientation", name)
        record.flip = record.flip if turn.flip is None else turn.flip
        record.rotation_deg = (
            record.rotation_deg if turn.rotation_deg is None else turn.rotation_deg
        )
    for name, affine in (inputs.transforms or {}).items():
        _section(state, "transforms", name).transform = affine.model_copy(deep=True)
    for name, regions in (inputs.damaged_regions or {}).items():
        _section(state, "damaged_regions", name).damaged_regions = normalized_entries(regions)
    for name, note in (inputs.damaged or {}).items():
        _section(state, "damaged", name).damage_note = note
    angles = "" if stack is None else f"(pitch {stack.pitch:.2f}, yaw {stack.yaw:.2f})"
    counted = (
        (inputs.positions, "{} position(s) set by the host"),
        (angles, "cutting angles set by the host " + angles),
        (inputs.section_angles(), "cutting angles of {} section(s) set by the host"),
        (inputs.orientation, "{} orientation(s) set by the host"),
        (inputs.transforms, "{} transform(s) set by the host"),
        (inputs.damaged_regions, "damage regions of {} section(s) from the host"),
        (inputs.damaged, "{} damage note(s) from the host"),
    )
    state.notes += [f"inputs: {words.format(len(given))}" for given, words in counted if given]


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
    """Check the host's damage marks as ``mark_damage`` checks the agent's: atlas regions, and
    sides the section's placement has; ``ValueError`` naming the section and what is wrong."""
    for name, regions in (spec.inputs.damaged_regions or {}).items():
        record = _section(state, "damaged_regions", name)
        try:
            names = checked_entries(workspace.atlas, regions, state.plane)
        except RefusedError as refused:
            raise ValueError(f"inputs.damaged_regions[{name!r}]: {refused.message}") from None
        refusal = side_pair_refusal(state, workspace, record, names)
        if refusal is not None:
            raise ValueError(f"inputs.damaged_regions[{name!r}]: {refusal.message}") from None


class InputsChanged(ValueError):
    """A job folder's state was made from other supplied inputs than the spec opening it."""


def changed_inputs(saved_spec: object, spec: JobSpec) -> list[str]:
    """The ``inputs`` keys whose values differ between the saved spec and *spec* (every key
    the new spec gives, when the saved ones no longer read)."""
    try:
        saved = _OBJECT.validate_python(saved_spec)
    except ValidationError:
        return []
    if "inputs" not in saved:
        return []
    new = spec.inputs.to_json()
    try:
        old = read_inputs(_OBJECT.validate_python(saved["inputs"] or {})).to_json()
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
