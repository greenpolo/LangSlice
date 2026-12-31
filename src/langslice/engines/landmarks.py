"""Apply a section's landmark pairs: their VisuAlign triangulation, applied."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy

from langslice.core.geometry import landmarks as geometry
from langslice.core.geometry.affine import orientation_fractions
from langslice.core.geometry.linear_placement import digest
from langslice.core.geometry.triangulation import (
    DegenerateMesh,
    PiecewiseAffine,
    visualign_mesh,
)
from langslice.core.geometry.warp_fields import mesh_fields, sample_field
from langslice.core.jsonable import JsonObject, JsonValue, to_jsonable
from langslice.core.maps.section_maps import section_frame
from langslice.core.refusal import RefusedError
from langslice.core.stack import record_store
from langslice.core.stack.deformable_record import DeformableRecord
from langslice.core.stack.deformation import DeformationRef, FitSummary, LandmarkWarp, Step
from langslice.core.stack.landmarks import Pair
from langslice.core.stack.record_build import deformation_record
from langslice.job.changing.warps import damage_on_plane
from langslice.job.landmarks import landmark_section

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


logger = logging.getLogger(__name__)


DISPLACEMENT_NOTE = (
    "displacement_mm is the whole deformation now applied to the section (every step "
    "since its linear placement, the landmark warp included); step_displacement_mm, when "
    "present, is only the change this application made over the warp it replaced or "
    "was applied onto."
)
MAX_FOLDS_LISTED = 8


@dataclass(frozen=True)
class LandmarksApplied:
    """What :func:`landmark_triangulation` applied, or found applied."""

    section: str
    written: bool
    built_from: tuple[str, ...]
    numbers: JsonObject
    folds: JsonObject | None
    composed: bool = False
    replaced: bool = False

    def reply(self) -> dict[str, Any]:
        """The tool's reply: ``status``, ``section``, ``written``, ``landmark_count``,
        ``built_from``, ``composed`` and ``replaced`` when written, the numbers, the note on the
        displacement figures, and ``folds``.
        """
        reply: dict[str, Any] = {
            "status": "ok",
            "section": self.section,
            "written": self.written,
            "landmark_count": len(self.built_from),
            "built_from": list(self.built_from),
        }
        if self.written:
            reply["composed"] = self.composed
            reply["replaced"] = self.replaced
        reply.update(self.numbers)
        reply["displacement_note"] = DISPLACEMENT_NOTE
        reply.update(_folds_reply(self.folds))
        return reply


def _degenerate_words(exc: DegenerateMesh, names: Sequence[str]) -> str:
    def ids(group: Sequence[int]) -> str:
        return ", ".join("a fixed corner" if i < 4 else names[i - 4] for i in group)

    groups = "; ".join(ids(group) for group in exc.vertices[:6])
    if exc.repeated:
        return (
            f"Pairs with the same section point cannot be triangulated ({groups}). "
            "Move one section endpoint of each group, or leave one pair out, then apply again."
        )
    return (
        f"The section points of {groups} lie on one line, a zero-area triangle. "
        "Move one of those section endpoints off the line, or leave one pair out, then apply "
        "again."
    )


def _folds(mesh: Any, points: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """The warp's folded triangles: the share of the section frame they cover and their vertices'
    pair ids.
    """
    triangles = [[names[i - 4] for i in sorted(tri) if i >= 4] for tri in mesh.folded_triangles()]
    if not triangles:
        return {}
    return {
        "area_fraction": round(mesh.folded_fraction(points), 5),
        "triangles": triangles,
    }


def _folds_reply(folds: Mapping[str, Any] | None) -> dict[str, Any]:
    """The reply's ``folds``: nothing when the warp has none."""
    if not folds:
        return {}
    triangles = folds["triangles"]
    ids = sorted({i for tri in triangles for i in tri}, key=lambda s: (len(s), s))
    return {
        "folds": {
            "area_fraction": folds["area_fraction"],
            "pairs": ids,
            "triangles": triangles[:MAX_FOLDS_LISTED],
            "triangle_count": len(triangles),
            "note": (
                "Folded triangles are applied as VisuAlign does (outlined in magenta on the "
                "picture). A fold means the section points of these pairs are ordered "
                "differently from their atlas points; fix those pairs' endpoints if it is wrong."
            ),
        }
    }


def _require_applicable(job: Job, record: SectionRecord) -> tuple[Pair, ...]:
    """The section's pairs, refusing too few of them or any placed against another plane."""
    pairs = geometry.section_pairs(record)
    if len(pairs) < 3:
        raise RefusedError(
            message=f"{record.id} has {len(pairs)} saved pair(s); at least "
            "three corresponding pairs are required (set_landmarks writes them); add pairs, "
            "then apply again.",
        )
    stale_ids = [pair.id for pair in pairs if geometry.stale(job.state, record, pair)]
    if stale_ids:
        raise RefusedError(
            pairs=stale_ids,
            message=f"Pairs {', '.join(stale_ids)} were placed against an "
            f"earlier atlas plane of {record.id}. Draw its current atlas "
            "plane with look, then send the section's pairs again with set_landmarks, "
            "their atlas endpoints placed on that plane.",
        )
    return pairs


def _mesh(
    names: Sequence[str],
    source: np.ndarray,
    target: np.ndarray,
    size: tuple[int, int],
) -> PiecewiseAffine:
    """The VisuAlign mesh of the pairs and the four fixed corners; invalid geometry is refused."""
    try:
        return visualign_mesh(source, target, size=size)
    except DegenerateMesh as exc:
        raise RefusedError(
            pairs=sorted({names[i - 4] for group in exc.vertices for i in group if i >= 4}),
            message=_degenerate_words(exc, names),
        ) from exc


def _landmark_reference(
    job: Job,
    section: SectionRecord,
    key: str,
    result: DeformableRecord,
    numbers: FitSummary,
    revision: str,
    pairs: Sequence[Pair],
    folds: dict[str, JsonValue],
    baseline: tuple[str | None, tuple[Step, ...], tuple[str, ...]],
) -> DeformationRef:
    """The deformation reference the section holds for a landmark application built on
    *baseline* (the deformation's key, steps and records; None key on the linear placement)."""
    baseline_key, baseline_steps, baseline_records = baseline
    step = Step(
        method="landmark_triangulation",
        start="linear" if baseline_key is None else "current",
        settings={"landmark_revision": revision, "landmark_count": len(pairs)},
    )
    warp = LandmarkWarp(
        revision=revision,
        pairs={p.id: geometry.pair_key(p) for p in pairs},
        folds=folds,
        baseline_key=baseline_key,
        baseline_steps=baseline_steps,
    )
    return DeformationRef(
        key=key,
        linear_key=record_store.linear_key(job.state, section),
        steps=(*baseline_steps, step),
        records=(record_store.folder_name(key), *baseline_records),
        summary=numbers,
        inverse_source=result.inverse_source,
        landmark=warp,
    )


def _unchanged(record: SectionRecord, pairs: Sequence[Pair]) -> LandmarksApplied:
    """Return the answer when the section's warp is the one these pairs make."""
    applied = record.deformation
    summary: JsonObject = {}
    if applied is not None and applied.summary is not None:
        summary = applied.summary.to_json()
    warp = geometry.landmark_warp(record)
    return LandmarksApplied(
        section=record.id,
        written=False,
        built_from=tuple(p.id for p in pairs),
        numbers=summary,
        folds=None if warp is None else warp.folds,
    )


def _baseline(
    job: Job, record: SectionRecord, current: DeformableRecord | None
) -> tuple[DeformableRecord | None, tuple[str | None, tuple[Step, ...], tuple[str, ...]], bool]:
    """``(the record a new landmark warp builds on, that one's key, steps and records,
    whether the warp replaces a landmark warp)``: the section's deformation, or, when that is a
    landmark warp itself, the deformation it was built on."""
    held = record.deformation
    if held is None or current is None:
        return None, (None, (), ()), False
    applied_warp = geometry.landmark_warp(record)
    if applied_warp is None:
        return current, (held.key, held.steps, held.records), False
    key = applied_warp.baseline_key
    below = None if key is None else job.deformations.get(record.id, key)
    if key is not None and below is None:
        raise RefusedError(
            message=f"{record.id}: the deformation its landmark warp was built on is not saved; "
            "write the section a new deformation first.",
        )
    return below, (key, applied_warp.baseline_steps, held.records[1:]), True


def landmark_triangulation(job: Job, workspace: Workspace, section: str) -> LandmarksApplied:
    """Apply the section's landmark pairs as a piecewise-affine warp, replacing an earlier landmark
    warp."""
    record = landmark_section(job, section)
    pairs = _require_applicable(job, record)
    pair_forms = [pair.to_json() for pair in pairs]
    revision = digest({"pairs": pair_forms, "mesh": "pairs and corners"})
    held = record.deformation
    applied_warp = geometry.landmark_warp(record)
    if applied_warp is not None and applied_warp.revision == revision:
        return _unchanged(record, pairs)
    started = time.monotonic()
    try:
        if record.transform is None:
            raise ValueError(workspace.settings.missing_transform)
        frame = section_frame(job.state, workspace, record)
        try:
            current = job.deformations.current(job.state, record)
        except RefusedError:
            logger.warning("Applied deformation of %s unreadable", record.id, exc_info=True)
            current = None
        if held is not None and current is None:
            raise RefusedError(
                message="The current deformation cannot be read; write the section a new one "
                "first.",
            )
        previous, baseline, replacing = _baseline(job, record, current)
        size = frame.fixed_size
        source = (
            geometry.transform(
                orientation_fractions(record.rotation_deg, record.flip),
                [p.section_fraction_xy for p in pairs],
            )
            * np.asarray(size)
            - 0.5
        )
        target = geometry.transform(
            frame.placement.plane_to_pixels(frame.spacing_mm), [p.atlas_native_xy for p in pairs]
        )
        if previous is not None:
            target += sample_field(previous.inverse_field_mm, target) / previous.mm_per_px
        names = [p.id for p in pairs]
        mesh = _mesh(names, source, target, size)
        yy, xx = np.indices((size[1], size[0]), dtype=float)
        points = np.stack([xx, yy], -1)
        mm = frame.spacing_mm
        forward_mm, inverse_mm = mesh_fields(mesh, size, mm)
        folds = _folds(mesh, points, names)
        if not (np.isfinite(forward_mm).all() and np.isfinite(inverse_mm).all()):
            raise ValueError("The mesh does not cover the full section frame")
        result = deformation_record(
            workspace.atlas,
            frame.placement,
            mm,
            forward_mm,
            inverse_mm,
            method="landmark_triangulation",
            inverse_source="exact inverse on the same landmark triangles",
            facts=to_jsonable(
                {
                    "tool": "landmark_triangulation",
                    "section_id": record.id,
                    "engine_version": scipy.__version__,
                    "runtime_s": time.monotonic() - started,
                    "landmark_revision": revision,
                    "landmark_baseline_key": baseline[0],
                    "pairs": pair_forms,
                    "mesh": {
                        "source_xy": mesh.source.tolist(),
                        "target_xy": mesh.target.tolist(),
                        "simplices": mesh.simplices.tolist(),
                    },
                }
            ),
            previous=previous,
            landmark_warp=True,
            damage=damage_on_plane(job.state, workspace, record, frame),
        )
    except (ValueError, OSError) as exc:
        raise RefusedError(message=str(exc)) from exc
    key = digest(
        {
            "landmarks": revision,
            "linear": record_store.linear_key(job.state, record),
            "previous": baseline[0],
        }
    )
    job.deformations.put(key, result)
    job.deformations.save(record.id, key, result)
    numbers = record_store.summary(result, current)
    reference = _landmark_reference(
        job, record, key, result, numbers, revision, pairs, to_jsonable(folds), baseline
    )
    job.set_section(record.id, deformation=reference)
    return LandmarksApplied(
        section=record.id,
        written=True,
        built_from=tuple(p.id for p in pairs),
        numbers=numbers.to_json(),
        folds=folds,
        composed=previous is not None,
        replaced=replacing,
    )
