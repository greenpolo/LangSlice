"""DeepSlice as a script calls it: ``langslice.engines.deepslice``.

Runs DeepSlice 1.2.8 (vendored beside this module, on TensorFlow, imported
only when a call runs; when its weights cannot be fetched a call is refused
``ENGINE_UNAVAILABLE``) on the sections as they are oriented (quarter turn and
flip), their delivered pixels, no preprocessing, each written with its long
edge at most *long_edge* pixels. Its anchorings go straight to LangSlice's
registration reader, in memory, which gives each section's position, the
cutting angles and the in-plane transform.

Signs. With ``order`` anterior first, DeepSlice's depth falls along the
index, so the interval it is given is NEGATIVE: the job's interval is passed
as ``-interval`` and a script never chooses a sign.
"""

from __future__ import annotations

import fnmatch
import statistics
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image

from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._deepslice import engine
from langslice.engines._deepslice.engine import Anchored
from langslice.engines._deepslice.network import ENGINE
from langslice.engines._shared.candidates import sections_of
from langslice.engines._shared.weights import weights_folder as weights_folder_of
from langslice.job.imports.readers import RegistrationEntry, RegistrationFile
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal
from langslice.library.proposals import Failed, Proposals
from langslice.runtime import executor

ATLASES = ("allen_mouse_*um", "ccfv3augmented_mouse_25um")
"""The atlases DeepSlice's networks were trained on (name patterns)."""
PLANE = "coronal"
TARGET = "ABA_Mouse_CCFv3_2017_25um.cutlas"
TRANSFORM_NOTE = "DeepSlice in-plane fit"


@plain_numbers
def deepslice(
    sections: Any,
    *,
    order: Sequence[str] = (),
    bad_sections: Sequence[str] | None = None,
    ensemble: bool = True,
    long_edge: int = 3072,
    weights_folder: str = "",
) -> Proposals:
    """DeepSlice's answer for *sections*, as proposals not written: each holds at DeepSlice's plane
    (``proposal.at_position_mm`` and the stack's voted ``at_angles``) and is
    the section's in-plane transform read there. Keep the plane by writing ``section.placed_at``
    with that position. One run over all of them, in this process; a section
    DeepSlice placed nowhere is in ``.failed``. *order* lists every section
    anterior to posterior when the cutting order is known; *bad_sections*
    are left out of DeepSlice's vote (None: those with marked damage).
    *ensemble*: DeepSlice averages its two mouse networks (the paper's model,
    its own default). *long_edge*: the long edge in pixels of the image
    written for DeepSlice (a file that size or smaller goes in with its
    delivered pixels; DeepSlice shrinks it to 299 itself). *weights_folder*:
    where its weights are kept; empty is ``~/.cache/langslice/deepslice``."""
    held = sections_of(sections)
    context = held[0].context()
    _check_atlas(context)
    run, ordered = _run_and_order(context, [section.id for section in held], list(order))
    bad = _bad_sections(context, run, None if bad_sections is None else list(bad_sections))
    interval = context.spec["position"].get("interval_um")
    signed = -float(interval) if ordered and interval else None

    weights = engine.fetched_weights(weights_folder_of(ENGINE, weights_folder))
    with tempfile.TemporaryDirectory(prefix="langslice-deepslice-") as folder:
        images = tuple(
            (section, _written(context, section, Path(folder), long_edge)) for section in run
        )
        answers = executor.run(
            engine.run_deepslice,
            images,
            weights,
            order=tuple(ordered),
            bad_sections=tuple(bad),
            interval_um=signed,
            ensemble=ensemble,
            cost=executor.Cost(cpu=0),
        )
    return Proposals(*_proposals(context, answers))


def _proposals(
    context: ToolContext, answers: list[Anchored]
) -> tuple[tuple[Proposal, ...], tuple[Failed, ...]]:
    """Read DeepSlice's anchorings as placements and make a proposal of each section."""
    registration = RegistrationFile(
        path="deepslice",
        format="quicknii-json",
        target=TARGET,
        aligner=None,
        atlas=None,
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
    read = context.exchange.read_registration(
        registration, sections=[answer.id for answer in answers], registered_on="oriented"
    )
    placed = {str(row["id"]): row for row in read["placements"]}
    refused = cast("dict[str, str]", read["refused"])
    rows = sorted(placed.values(), key=lambda row: (row["position_mm"], row["id"]))
    made: list[Proposal] = []
    if rows:
        stack = (
            statistics.median(row["pitch_deg"] for row in rows),
            statistics.median(row["yaw_deg"] for row in rows),
        )
        names = [str(row["id"]) for row in rows]
        planes: dict[object, dict[str, Any]] = {
            str(row["id"]): {"position_mm": row["position_mm"], "angles": stack} for row in rows
        }
        at = context.exchange.read_registration(
            registration, sections=names, at=planes, registered_on="oriented"
        )
        params = {str(row["id"]): row["params"] for row in at["placements"]}
        for name in names:
            plane = planes[name]
            here = context.section(name)
            if params.get(name) is None:
                proposal = here.placed_at(plane["position_mm"])
            else:
                proposal = here.transform_from(params=tuple(params[name]), note=TRANSFORM_NOTE)
            made.append(proposal.at(position_mm=plane["position_mm"], angles=stack))
    failed = [
        Failed(
            answer.id,
            None,
            None,
            RefusedError(
                RefusalCode.FIT_FAILED,
                f"DeepSlice placed {answer.id} nowhere: "
                f"{refused.get(answer.id) or 'not placed by the registration reader'}",
            ),
        )
        for answer in sorted(answers, key=lambda answer: answer.id)
        if answer.id not in placed
    ]
    return tuple(made), tuple(failed)


def _check_atlas(context: ToolContext) -> None:
    """Refuse a job DeepSlice's networks do not know: another atlas or plane."""
    atlas, plane = context.atlas.name, str(context.spec.get("plane", ""))
    if plane != PLANE or not any(fnmatch.fnmatchcase(atlas, name) for name in ATLASES):
        raise RefusedError(
            RefusalCode.PRECONDITION,
            f"DeepSlice knows the Allen mouse atlas ({', '.join(ATLASES)}) cut {PLANE}ly; "
            f"this job is {atlas}, {plane or 'no plane'}",
        )


def _run_and_order(
    context: ToolContext, sections: list[str], order: list[str]
) -> tuple[list[str], list[str]]:
    """Return the section ids run and the cutting order as ids."""
    run = [context.section(name).id for name in sections]
    if len(set(run)) != len(run):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "a section is named twice in sections")
    ordered = [context.section(name).id for name in order]
    if ordered and (len(set(ordered)) != len(ordered) or set(ordered) != set(run)):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "order must list every section run exactly once, anterior to posterior",
        )
    if ordered and len(run) < 2:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "order needs at least two sections")
    return run, ordered


def _bad_sections(context: ToolContext, run: list[str], names: list[str] | None) -> list[str]:
    """Return the bad sections: those named, else those with marked damage."""
    if names is None:
        bad = [section for section in run if context.section(section).damaged_regions]
    else:
        bad = [context.section(name).id for name in names]
        outside = [section for section in bad if section not in run]
        if outside:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"bad_sections names sections that are not run: {outside}"
            )
    if len(set(bad)) >= len(run):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "every section is a bad section; DeepSlice needs at least one section to vote",
        )
    return bad


def _written(context: ToolContext, section: str, folder: Path, long_edge: int) -> Path:
    """Write a section as it is oriented, its delivered pixels, as ``<folder>/<section>.png``."""
    array = context.section(section).raster(level=long_edge, raw=True).array
    name = section if section.lower().endswith(".png") else f"{section}.png"
    path = folder / name
    Image.fromarray(np.asarray(array, np.uint8)).save(path)
    return path
