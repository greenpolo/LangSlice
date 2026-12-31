"""DeepSlice as a script calls it: ``langslice.engines.deepslice``."""

from __future__ import annotations

import fnmatch
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from langslice.core.atlas.planes import SlicePlane
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.engines.deepslice_fit import engine
from langslice.engines.deepslice_fit.engine import Anchored
from langslice.engines.registration import sections_of
from langslice.job.imports.readers import RegistrationEntry, RegistrationFile
from langslice.job.registration import (
    Failed,
    Registration,
    Registrations,
    params_registration,
)
from langslice.job.section import Reach
from langslice.runtime import executor
from langslice.runtime.files import scratch_folder

if TYPE_CHECKING:
    from langslice.job.imports.placements import ImportResult
    from langslice.job.section import Section

ATLASES = ("allen_mouse_*um", "ccfv3augmented_mouse_25um")
"""The atlases DeepSlice's networks were trained on (name patterns)."""
PLANE = "coronal"
TARGET = "ABA_Mouse_CCFv3_2017_25um.cutlas"
TRANSFORM_NOTE = "DeepSlice in-plane fit"


@plain_numbers
def deepslice(
    sections: Section | Sequence[Section],
    *,
    order: Sequence[str] = (),
    bad_sections: Sequence[str] | None = None,
    ensemble: bool = True,
    long_edge: int = 3072,
) -> Registrations:
    """DeepSlice's answer for *sections* in one run, as registrations not written. Each holds at
    DeepSlice's plane (``position_mm``, the stack's voted ``angles``) and is the section's
    in-plane transform read there; ``section.placed_at(position)`` keeps the position alone. A
    section DeepSlice placed nowhere is in ``.failed``.

    - *order*: every section anterior to posterior, when the cutting order is known.
    - *bad_sections*: left out of DeepSlice's vote (None: those with marked damage).
    - *ensemble*: average DeepSlice's two mouse networks (the paper's model and its default).
    - *long_edge*: the long edge in pixels of the image written for DeepSlice, which shrinks it to
      299 itself.
    """
    held = sections_of(sections)
    reach = held[0].reach
    _check_atlas(reach)
    run, ordered = _run_and_order(reach, [section.id for section in held], list(order))
    bad = _bad_sections(reach, run, None if bad_sections is None else list(bad_sections))
    interval = reach.run.spec.position.interval_um
    signed = -float(interval) if ordered and interval else None

    engine.fetched_weights()
    rank = {section: index + 1 for index, section in enumerate(ordered)}
    with scratch_folder("langslice-deepslice-") as folder:
        images = tuple(
            (
                section,
                _written(
                    reach,
                    section,
                    Path(folder) / engine.image_name(index, rank.get(section)),
                    long_edge,
                ),
            )
            for index, section in enumerate(run)
        )
        answers = executor.run(
            engine.run_deepslice,
            images,
            numbered=bool(ordered),
            bad_sections=tuple(bad),
            interval_um=signed,
            ensemble=ensemble,
            cost=executor.Cost(cpu=0),
        )
    return Registrations(*_registrations(reach, answers))


def _registrations(
    reach: Reach, answers: list[Anchored]
) -> tuple[tuple[Registration, ...], tuple[Failed, ...]]:
    """Read DeepSlice's anchorings as placements and make a registration of each section."""
    registration = RegistrationFile(
        path="deepslice",
        format="quicknii-json",
        target=TARGET,
        aligner=None,
        entries=[
            RegistrationEntry(
                filename=answer.id,
                nr=answer.nr,
                size=(answer.width, answer.height),
                anchoring=answer.anchoring,
            )
            for answer in answers
        ],
    )
    read = _placements(reach, registration, [answer.id for answer in answers])
    placed = {one.section_id: one.placement.plane for one in read.placements}
    rows = sorted(placed.items(), key=lambda row: (round(row[1].position_mm, 4), row[0]))
    made: list[Registration] = []
    if rows:
        pitch = statistics.median(round(plane.pitch_deg, 3) for _, plane in rows)
        yaw = statistics.median(round(plane.yaw_deg, 3) for _, plane in rows)
        planes = {name: SlicePlane(round(plane.position_mm, 4), pitch, yaw) for name, plane in rows}
        at = _placements(reach, registration, list(planes), planes)
        params = {one.section_id: one.placement.params for one in at.placements}
        for name, plane in planes.items():
            if name in params:
                found = params_registration(
                    reach,
                    reach.records.get(name),
                    params[name],
                    note=TRANSFORM_NOTE,
                    position_mm=plane.position_mm,
                    angles=plane.angles,
                )
            else:
                found = reach.section(name).placed_at(plane.position_mm)
            made.append(found.at(position_mm=plane.position_mm, angles=plane.angles))
    refused = read.refused
    failed = [
        Failed(
            answer.id,
            None,
            None,
            RefusedError(
                f"DeepSlice placed {answer.id} nowhere: "
                f"{refused.get(answer.id) or 'not placed by the registration reader'}",
            ),
        )
        for answer in sorted(answers, key=lambda answer: answer.id)
        if answer.id not in placed
    ]
    return tuple(made), tuple(failed)


def _check_atlas(reach: Reach) -> None:
    """Refuse a job DeepSlice's networks do not know: another atlas or plane."""
    atlas, plane = reach.run.spec.atlas, str(reach.run.spec.plane)
    if plane != PLANE or not any(fnmatch.fnmatchcase(atlas, name) for name in ATLASES):
        raise RefusedError(
            f"DeepSlice knows the Allen mouse atlas ({', '.join(ATLASES)}) cut {PLANE}ly; "
            f"this job is {atlas}, {plane or 'no plane'}",
        )


def _run_and_order(
    reach: Reach, sections: list[str], order: list[str]
) -> tuple[list[str], list[str]]:
    """Return the section ids run and the cutting order as ids."""
    run = [reach.section(name).id for name in sections]
    if len(set(run)) != len(run):
        raise RefusedError("a section is named twice in sections")
    ordered = [reach.section(name).id for name in order]
    if ordered and (len(set(ordered)) != len(ordered) or set(ordered) != set(run)):
        raise RefusedError(
            "order must list every section run exactly once, anterior to posterior",
        )
    if ordered and len(run) < 2:
        raise RefusedError("order needs at least two sections")
    return run, ordered


def _bad_sections(reach: Reach, run: list[str], names: list[str] | None) -> list[str]:
    """Return the bad sections: those named, else those with marked damage."""
    if names is None:
        bad = [section for section in run if reach.section(section).damaged_regions]
    else:
        bad = [reach.section(name).id for name in names]
        outside = [section for section in bad if section not in run]
        if outside:
            raise RefusedError(f"bad_sections names sections that are not run: {outside}")
    if len(set(bad)) >= len(run):
        raise RefusedError(
            "every section is a bad section; DeepSlice needs at least one section to vote",
        )
    return bad


def _written(reach: Reach, section: str, path: Path, long_edge: int) -> Path:
    """Write a section as it is oriented, its delivered pixels, as the PNG *path*."""
    from langslice.core.sections.images import FileColours
    from langslice.core.sections.renders import render_slice

    record = reach.records.get(section)
    render_slice(reach.run.workspace, record, long_edge=long_edge, look=FileColours()).convert(
        "RGB"
    ).save(path)
    return path


def _placements(
    reach: Reach,
    registration: RegistrationFile,
    names: list[str],
    planes: Mapping[str, SlicePlane] | None = None,
) -> ImportResult:
    """DeepSlice's anchorings read as placements of the sections *names*, each read on the section
    as its orientation turns it, at the file's own plane or at *planes*. Nothing is written."""
    from langslice.job.imports.placements import import_placements

    reach.records.fresh()
    return import_placements(
        registration,
        reach.run.workspace,
        section_ids=names,
        orientations={r.id: (r.rotation_deg, r.flip) for r in reach.run.state.slices},
        planes={
            name: (plane.position_mm, plane.pitch_deg, plane.yaw_deg)
            for name, plane in (planes or {}).items()
        },
        registered_on="oriented",
        width_mapped=True,
    )
