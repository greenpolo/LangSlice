"""DeepSlice's answer as proposals: what ``langslice.engines.deepslice`` returns.

:func:`proposals` runs DeepSlice 1.2.8 (vendored beside this module, run in
this process by ``engine.py`` on TensorFlow, imported only when a call runs;
when its weights cannot be fetched a call is refused ``ENGINE_UNAVAILABLE``)
on the sections as they are oriented (quarter turn and flip), their delivered
pixels, no preprocessing, each written with its long edge at most
:data:`Options.long_edge` pixels. The run's files go in a folder deleted after.

Signs. With ``order`` anterior first, DeepSlice's depth falls along the
index, so the interval it is given is NEGATIVE: the job's interval is passed
as ``-interval`` and a script never chooses a sign.
"""

from __future__ import annotations

import fnmatch
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._deepslice import engine
from langslice.engines._deepslice.engine import EngineRequest
from langslice.engines._deepslice.network import ENGINE
from langslice.engines._deepslice.proposal import (
    Plane,
    ProposalRow,
    in_plane_params,
    proposal_rows,
    voted_angles,
)
from langslice.engines._shared.weights import weights_folder
from langslice.library.context import ToolContext
from langslice.library.proposal import Proposal
from langslice.runtime import executor

NAMED, MARKED = "named", "marked damage"
ATLASES = ("allen_mouse_*um", "ccfv3augmented_mouse_25um")
"""The atlases DeepSlice's networks were trained on (name patterns)."""
PLANE = "coronal"
TRANSFORM_NOTE = "DeepSlice in-plane fit"


@dataclass(frozen=True)
class Options:
    """Hold how DeepSlice runs.

    Parameters
    ----------
    ensemble
        Whether DeepSlice averages its two mouse networks (the paper's
        two-network model, DeepSlice's own default for mouse).
    long_edge
        The long edge, in pixels, of the image written for DeepSlice; a file
        of that size or smaller goes in with its delivered pixels, and
        DeepSlice shrinks it to 299 itself.
    cache_folder
        Where DeepSlice's weights are kept; empty is
        ``~/.cache/langslice/deepslice``.
    """

    ensemble: bool = True
    long_edge: int = 3072
    cache_folder: str = ""

    @property
    def weights_folder(self) -> Path:
        """Return the folder that keeps DeepSlice's weights."""
        return weights_folder(ENGINE, self.cache_folder)


@dataclass(frozen=True)
class _Ran:
    """Hold one DeepSlice run, its rows in proposed order and its voted angles."""

    run: engine.EngineRun
    rows: list[ProposalRow]
    stack: tuple[float, float] | None


def _ran(
    context: ToolContext,
    options: Options,
    run_ids: list[str],
    ordered: list[str],
    bad: Mapping[str, str],
    signed: float | None,
    folder: Path,
) -> _Ran:
    """Run DeepSlice on *run_ids*, its images and files under *folder*."""
    weights = engine.fetched_weights(options.weights_folder)
    images = tuple((section, _write_png(context, section, folder, options)) for section in run_ids)
    request = EngineRequest(
        images=images,
        order=tuple(ordered),
        bad_sections=tuple(bad),
        interval_um=signed,
        ensemble=options.ensemble,
        weights=weights,
        out_folder=folder / "engine",
    )
    run = executor.run(engine.run_deepslice, request, cost=executor.Cost(cpu=0))
    engine.save_run(request, run, folder / "out.json")
    rows = proposal_rows(context, run)
    rows.sort(key=_proposed_order)
    return _Ran(run, rows, voted_angles(rows))


def proposals(
    context: ToolContext,
    options: Options,
    sections: list[str],
    order: list[str],
    bad_sections: list[str] | None,
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """DeepSlice's answer for *sections* as proposals not written, and each
    section it placed nowhere with its refusal: what
    ``langslice.engines.deepslice`` returns. Each proposal holds at
    DeepSlice's plane (``at_position_mm``, and the stack's voted angles as
    ``at_angles``): its in-plane transform read there, or, where the section
    has no pixel size, its position alone. One run over
    the sections, in this process, its files in a folder deleted after."""
    _check_atlas(context)
    run_ids, ordered = _run_and_order(context, sections, order)
    bad = _bad_sections(context, run_ids, bad_sections)
    interval = _job_interval(context)
    signed = -interval if ordered and interval else None
    with tempfile.TemporaryDirectory(prefix="langslice-deepslice-") as folder:
        ran = _ran(context, options, run_ids, ordered, bad, signed, Path(folder))
        planes: dict[str, Plane] = {
            row.id: (row.final.position_mm, ran.stack or context.section(row.id).angles)
            for row in ran.rows
            if row.final is not None and row.refused is None
        }
        params = in_plane_params(context, ran.run, planes)
    made: list[Proposal] = []
    failed: list[tuple[str, RefusedError]] = []
    for row in ran.rows:
        plane = planes.get(row.id)
        if plane is None:
            failed.append(
                (
                    row.id,
                    RefusedError(
                        RefusalCode.FIT_FAILED,
                        f"DeepSlice placed {row.id} nowhere: {row.refused or 'no plane'}",
                    ),
                )
            )
            continue
        here = context.section(row.id)
        numbers = params.get(row.id)
        if numbers is not None:
            proposal = here.transform_from(params=numbers, note=TRANSFORM_NOTE)
        else:
            proposal = here.placed_at(plane[0])
        made.append(proposal.at(position_mm=plane[0], angles=plane[1]))
    return made, failed


def _check_atlas(context: ToolContext) -> None:
    """Refuse a job DeepSlice's networks do not know: another atlas or plane."""
    atlas, plane = context.atlas.name, str(context.spec.get("plane", ""))
    if plane != PLANE or not any(fnmatch.fnmatchcase(atlas, name) for name in ATLASES):
        raise RefusedError(
            RefusalCode.PRECONDITION,
            f"DeepSlice knows the Allen mouse atlas ({', '.join(ATLASES)}) cut {PLANE}ly; "
            f"this job is {atlas}, {plane or 'no plane'}",
        )


def _proposed_order(row: ProposalRow) -> tuple[bool, float, str]:
    """Order rows by proposed position; unplaced rows last."""
    return row.position_mm is None, row.position_mm or 0.0, row.id


def _run_and_order(
    context: ToolContext, sections: list[str], order: list[str]
) -> tuple[list[str], list[str]]:
    """Return the section ids run and the cutting order as ids."""
    run = [section.id for section in context.sections]
    if sections:
        run = [context.section(name).id for name in sections]
    if len(set(run)) != len(run):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "a section is named twice in sections")

    ordered = [context.section(name).id for name in order]
    repeated = len(set(ordered)) != len(ordered)
    if ordered and (repeated or set(ordered) != set(run)):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "order must list every section run exactly once, anterior to posterior",
        )
    if ordered and len(run) < 2:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "order needs at least two sections")

    return run, ordered


def _bad_sections(context: ToolContext, run: list[str], names: list[str] | None) -> dict[str, str]:
    """Return the bad sections and why: those named, else the marked."""
    if names is None:
        bad = {section: MARKED for section in run if context.section(section).damaged_regions}
    else:
        bad = _named_bad(context, run, names)
    if len(bad) >= len(run):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "every section is a bad section; DeepSlice needs at least one section to vote",
        )
    return bad


def _named_bad(context: ToolContext, run: list[str], names: list[str]) -> dict[str, str]:
    """Return the bad sections a call names, each run."""
    named = [context.section(name).id for name in names]
    outside = [section for section in named if section not in run]
    if outside:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"bad_sections names sections that are not run: {outside}",
        )
    return dict.fromkeys(named, NAMED)


def _job_interval(context: ToolContext) -> float | None:
    """Return the job's section interval in micrometres, or None."""
    interval = context.spec["position"].get("interval_um")
    return None if interval is None else float(interval)


def _write_png(context: ToolContext, section: str, folder: Path, options: Options) -> Path:
    """Write a section as it is oriented, its delivered pixels."""
    raster = context.section(section).raster(level=options.long_edge, raw=True)
    return write_png(raster.array, folder, section)


def write_png(array: np.ndarray, folder: Path, section: str) -> Path:
    """Write an image handed to an engine, as ``<folder>/images/<section>.png``.

    Parameters
    ----------
    array
        The pixels, uint8, grey or RGB.
    folder
        The call's folder.
    section
        The section's filename.

    Returns
    -------
    Path
        The file.
    """
    name = section if section.lower().endswith(".png") else f"{section}.png"
    path = folder / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, np.uint8)).save(path)
    return path
