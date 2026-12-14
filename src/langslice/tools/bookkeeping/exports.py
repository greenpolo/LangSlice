"""Writing a job's derived files: each section's maps and the stack's exports.

``export_maps`` (a verb of the CLI and the library, not of the model-facing
doors) writes, from the stack as it stands:

- per placed section (``sections/<name>/``,
:mod:`langslice.job.exports.public_files`):
  ``coords.tif``, ``labels.tif``, ``labels_fiji.tif`` + ``labels.csv``,
  ``residual.tif`` (with an applied deformation) and ``maps.json``, on the
  section's working copy (what every picture is drawn from) or with
  *full_resolution* on the file's own pixels
  (:func:`langslice.core.maps.section_maps.section_maps`);
- ``exports/quicknii.json`` (every placed section's linear anchoring, made
  perpendicular) and ``exports/visualign.json`` (the same, with VisuAlign
  markers of each applied deformation and of the shear the perpendicular
  anchoring drops) (:func:`langslice.job.exports.quint.job_export`);
- ``registration.json`` again, so it lists the files just written;
- ``exports/layers/``: a copy of the layers scripts left on the sections,
  with a manifest (:func:`langslice.job.layer_store.export_layers`), only when
  a section has layers.

``submit`` writes the stack's exports (:func:`export_stack`: the QuickNII
and VisuAlign files, ``registration.json`` and the layers), never the
per-section maps.
:func:`section_maps` computes one section's maps in memory, writing nothing.

Nothing in the state changes (no write). A job that persists nothing
(``Job.persist`` False, a dry run) writes nothing and reports what would be
written.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langslice.core.maps.section_maps import (
    placement_problem,
    section_frame,
)
from langslice.core.refusal import RefusalCode
from langslice.tools.bookkeeping.applied import applied_warp
from langslice.tools.bookkeeping.quint_export import quint_paths, write_quint
from langslice.tools.refusal import named_section, named_sections
from langslice.tools.run import Run, as_list

if TYPE_CHECKING:
    from langslice.core.fits.deformable.record import DeformableRecord
    from langslice.core.maps.section_maps import SectionMaps
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.exports.public_files import PlacedCells
    from langslice.job.job import Job

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Exported:
    """What :func:`export_maps` wrote (or, on a dry run, would write)."""

    files: list[tuple[str, str]] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    full_resolution: bool = False
    written: bool = True
    seconds: float = 0.0
    circular: list[dict[str, Any]] = field(default_factory=list)
    cells_skipped: list[dict[str, str]] = field(default_factory=list)


def export_maps(
    job: Job,
    workspace: Workspace,
    ids: Sequence[str] | None = None,
    *,
    full_resolution: bool = False,
) -> Exported:
    """Write the maps of *ids* (every section when None or empty) and the
    stack's exports (see the module text). A section without a placement
    (no position or transform), or whose files cannot be read, is skipped
    with its reason. ``NOT_FOUND`` when *ids* names a section the
    job does not have.

    Beside other writers (a running agent, CLI calls): the stack is read under
    the job lock after a sync (:meth:`~langslice.job.job.Job.writing`), each
    section's maps are computed OUTSIDE the lock from that snapshot, and
    written under it only when the section's inputs are unchanged
    (:func:`langslice.tools.stale.section_inputs`); a changed section is
    skipped as ``STALE_INPUT``. The exports and ``registration.json`` are
    written last, under the lock, from the stack as it then stands."""
    from langslice.core.pictures.layers import atlas_facts
    from langslice.job.exports import public_files as formats
    from langslice.tools.stale import section_inputs

    started = time.perf_counter()
    with job.writing():
        state = copy.deepcopy(job.state)
    records = state.in_order()
    if ids:
        chosen = {record.id for record in named_sections(state, ids)}
        targets = [record for record in records if record.id in chosen]
    else:
        targets = records
    layout = job.layout
    persist = job.persist
    files: list[tuple[str, str]] = []
    done: list[str] = []
    skipped: list[dict[str, str]] = []
    circular: list[dict[str, Any]] = []
    cells_skipped: list[dict[str, str]] = []
    atlas = workspace.atlas
    facts = atlas_facts(atlas)
    for record in targets:
        problem = placement_problem(state, record)
        if problem is not None:
            skipped.append({"id": record.id, "reason": problem})
            continue
        try:
            frame = section_frame(state, workspace, record)
            warp, stored = applied_warp(job, state, record)
        except (OSError, ValueError) as exc:
            skipped.append({"id": record.id, "reason": str(exc)})
            continue
        if not persist:
            folder = layout.section_dir(record.id)
            names = dict(formats.SECTION_FILES)
            if warp is None:
                names.pop("residual")
            if not workspace.settings.cell_channels:
                names.pop("cells")
            files += [(str(folder / name), kind) for kind, name in names.items()]
            done.append(record.id)
            continue
        computed_from = section_inputs(state, record, deformation=True)
        try:
            maps = _section_maps(workspace, frame, warp, full_resolution)
        except (OSError, ValueError) as exc:
            logger.warning("Could not compute the maps of %s", record.id, exc_info=True)
            skipped.append({"id": record.id, "reason": str(exc)})
            continue
        placed, unread = placed_cells(workspace, state, record, frame, warp)
        cells_skipped += unread
        with job.writing():
            current = job.state.by_id(record.id)
            if (
                current is None
                or section_inputs(job.state, current, deformation=True) != computed_from
            ):
                skipped.append(
                    {
                        "id": record.id,
                        "reason": f"{RefusalCode.STALE_INPUT}: the section "
                        "changed while its maps were computed; export it again",
                    }
                )
                continue
            entry = formats.section_entry(job.state, workspace, layout, current, facts)
            try:
                cells_written = formats.write_cells(layout, record.id, placed, atlas)
            except OSError as exc:
                logger.warning("Could not write the cells of %s", record.id, exc_info=True)
                cells_written = []
                cells_skipped.append({"id": record.id, "reason": str(exc)})
            try:
                written = cells_written + formats.write_section_maps(
                    layout,
                    maps,
                    atlas,
                    parameters_digest=entry["parameters_digest"],
                    deformation_record=stored,
                )
            except (OSError, ValueError) as exc:
                logger.warning("Could not write the maps of %s", record.id, exc_info=True)
                skipped.append({"id": record.id, "reason": str(exc)})
                continue
        fitted = [held.cells.channel.name for held in placed if held.fitted_on]
        if fitted:
            circular.append({"id": record.id, "channels": fitted})
        files += [(str(path), kind) for path, kind in written]
        done.append(record.id)
    exports_dir = layout.exports_dir
    if persist:
        with job.writing():
            files += _write_exports(job, workspace, facts)
    else:
        files += quint_paths(state, exports_dir)
        files.append((str(layout.folder / "registration.json"), "registration"))
    return Exported(
        files=files,
        sections=done,
        skipped=skipped,
        full_resolution=bool(full_resolution),
        written=persist,
        seconds=time.perf_counter() - started,
        circular=circular,
        cells_skipped=cells_skipped,
    )


def export_stack(job: Job, workspace: Workspace) -> Exported:
    """Write the stack's exports and ``registration.json`` (no per-section
    maps; see the module text), under the job lock, from the stack as it
    stands. A job that persists nothing writes nothing (``written``
    False)."""
    from langslice.core.pictures.layers import atlas_facts

    started = time.perf_counter()
    if not job.persist:
        return Exported(written=False)
    with job.writing():
        files = _write_exports(job, workspace, atlas_facts(workspace.atlas))
    return Exported(files=files, seconds=time.perf_counter() - started)


def section_maps(
    job: Job,
    workspace: Workspace,
    section: str,
    *,
    full_resolution: bool = False,
) -> SectionMaps:
    """One section's maps as :func:`export_maps` writes them, in memory and
    written nowhere (:class:`langslice.core.maps.section_maps.SectionMaps`:
    ``coords``,
    ``labels``, ``residual`` (None without a deformation), the grid's
    ``pixel_to_atlas_um``, ``grid_size``, ``um_per_px``), from the stack as
    it stands after a sync. ``NOT_FOUND`` for a name that is no
    section's; ``ValueError`` saying why for a section without a placement,
    or whose applied record or image file cannot be read."""
    with job.writing():
        state = copy.deepcopy(job.state)
    record = named_section(state, section)
    problem = placement_problem(state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    frame = section_frame(state, workspace, record)
    warp, _stored = applied_warp(job, state, record)
    return _section_maps(workspace, frame, warp, full_resolution)


def placed_cells(
    workspace: Workspace,
    state: Stack,
    record: Section,
    frame: Any,
    warp: DeformableRecord | None,
) -> tuple[list[PlacedCells], list[dict[str, str]]]:
    """Every cell channel's cells of the section, placed in the atlas through its current
    registration, each marked when a fit of that registration read the channel's image
    (:func:`langslice.core.sections.cells.fitting_channels`); and each channel whose file
    could not be read, with why."""
    from langslice.core.geometry.transforms import AffineTransform
    from langslice.core.sections.cells import (
        fitting_channels,
        section_cells,
        section_ids_of,
    )
    from langslice.job.exports.public_files import PlacedCells

    channels = workspace.settings.cell_channels
    fitted = set(fitting_channels(record, channels))
    ids = section_ids_of(state)
    out: list[PlacedCells] = []
    unread: list[dict[str, str]] = []
    for channel in channels:
        try:
            cells = section_cells(workspace, channel, record.id, ids)
        except (OSError, ValueError, KeyError) as exc:
            unread.append({"id": record.id, "channel": channel.name, "reason": str(exc)})
            continue
        if cells is None:
            continue
        to_native = frame.to_native(warp) @ AffineTransform(frame.grid().affine)
        um, regions = frame.place(to_native.transform_points(cells.xy_px[:, :2]))
        out.append(PlacedCells(cells, um, regions, fitted_on=channel.name in fitted))
    return out, unread


def _section_maps(
    workspace: Workspace, frame: Any, warp: DeformableRecord | None, full_resolution: bool
) -> Any:
    """The section's maps (looked up on the core module at call time)."""
    from langslice.core.maps import section_maps as maps

    return maps.section_maps(workspace, frame, warp, full_resolution=full_resolution)


def _write_exports(
    job: Job,
    workspace: Workspace,
    facts: dict[str, Any],
) -> list[tuple[str, str]]:
    """The stack's exports (every placed section, whatever the call named)
    and ``registration.json``, from the job's state as it stands. Call it
    under the job lock."""
    from langslice.job.exports import public_files as formats

    state = job.state
    layout = job.layout
    files = write_quint(job, workspace, facts)
    path = formats.write_registration(layout, state, workspace)
    if path is not None:
        files.append((str(path), "registration"))
    if any(record.layers for record in state.slices):
        from langslice.job.layer_store import export_layers

        files += [
            (str(layout.resolve(relative)), "layer") for relative in export_layers(layout, state)
        ]
    return files


CIRCULAR_NOTE = (
    "These sections' registrations were fitted on these channels' cell images, so the "
    "atlas borders were pulled onto those very cells: their regions in cells_ccf.csv "
    "(fitted_on true) are not independent counts. Count a channel no fit read, or "
    "refit without it."
)


def export_maps_tool(run: Run, sections: Sequence[str], full_resolution: bool) -> dict[str, Any]:
    """Run the ``export_maps`` verb: write the maps and exports, answer.

    Parameters
    ----------
    run
        The run the tool is called in.
    sections, full_resolution
        The declared arguments as the model sent them
        (``tools/descriptions/bookkeeping.py``).

    Returns
    -------
    dict
        The reply: ``status`` (``error``, ``PRECONDITION``, when every
        section named was skipped), the sections written and skipped, the
        files written, and the time it took.
    """
    done = export_maps(
        run.job, run.workspace, as_list(sections), full_resolution=bool(full_resolution)
    )
    exported = bool(done.sections or not done.skipped)
    status = "ok" if exported else "error"
    result: dict[str, Any] = {"status": status}
    if not exported:
        result["error"] = RefusalCode.PRECONDITION
        result["message"] = (
            "Nothing was exported: each skipped section's reason is under skipped; place the "
            "section first."
        )
    result.update(
        written=done.sections,
        skipped=done.skipped,
        full_resolution=done.full_resolution,
        files_written=done.written,
        files=[{"path": path, "kind": kind} for path, kind in done.files],
        seconds=round(done.seconds, 2),
    )
    if done.cells_skipped:
        result["cells_skipped"] = done.cells_skipped
    if done.circular:
        result["circular"] = done.circular
        result["circular_note"] = CIRCULAR_NOTE
    return result
