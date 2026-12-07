"""The native engines as proposals: ``Section.fit``.

:func:`fit_proposal` runs a native engine (the Elastix affine, FireANTs SyN)
with settings of the caller's and returns a proposal that is not written.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.refusal import RefusalCode, Refused
from langslice.plugins.proposal import Proposal, digest_now, map_proposal, params_proposal
from langslice.tools.changing import warps

if TYPE_CHECKING:
    from langslice.core.stack.section import Section as SectionRecord
    from langslice.plugins.section import Reach


SCRIPT_MASK = "script"


def _section_mask(mask: Any, record: SectionRecord) -> tuple[str, np.ndarray | None]:
    """*mask* as a fit takes it: ``("none" or a saved mask's name, None)``, or
    a :class:`~langslice.plugins.masks.SectionMask` of the script's as
    ``("script", its weights)``. Anything else is ``BAD_ARGUMENT``."""
    from langslice.plugins.masks import SectionMask

    if isinstance(mask, SectionMask):
        if mask.section_id != record.id:
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                f"the mask belongs to {mask.section_id}, not {record.id}",
            )
        return SCRIPT_MASK, np.asarray(mask.weights, dtype=np.float32)
    if isinstance(mask, str):
        return mask.strip() or "none", None
    raise Refused(
        RefusalCode.BAD_ARGUMENT,
        "mask is 'none', the name of one of the section's masks, or a SectionMask",
    )


def _atlas_left_out(reach: Reach, record: SectionRecord, atlas_mask: Any) -> np.ndarray | None:
    """A script's :class:`~langslice.plugins.masks.AtlasMask` as the native
    plane pixels a fit leaves out (its margin is the fit's own); None for none."""
    from langslice.plugins.masks import AtlasMask
    from langslice.plugins.section import section_of

    if atlas_mask is None:
        return None
    if not isinstance(atlas_mask, AtlasMask):
        raise Refused(RefusalCode.BAD_ARGUMENT, "atlas_mask is an AtlasMask or None")
    return atlas_mask.on(section_of(reach, record), margin=False)


def _fireants(
    reach: Reach,
    record: SectionRecord,
    *,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    mask: Any = "none",
    atlas_mask: Any = None,
    smoothness_um: float = 80.0,
    metric: str = "mutual_information",
    edges: bool = True,
    detail: str = "standard",
    start: str = "linear",
    marked: bool = True,
    note: str = "",
    digest: str,
) -> Proposal:
    """Run FireANTs SyN on *record* and return its deformation as a proposal."""
    from langslice.core.atlas.images import resolve_image
    from langslice.core.fits.deformable.render import composed_native_grid
    from langslice.tools.fitting import deformable, fit_regions

    workspace = reach.run.workspace
    label, weights = _section_mask(mask, record)
    left_out_pixels = _atlas_left_out(reach, record, atlas_mask)
    if str(metric) not in deformable.METRICS:
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"metric is one of {list(deformable.METRICS)}; got {metric!r}",
        )
    if str(detail) not in deformable.DETAILS:
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"detail is one of {list(deformable.DETAILS)}; got {detail!r}",
        )
    try:
        regions = fit_regions.region_entries(workspace, reach.run.job.state, list(restrict_to))
        left_out = fit_regions.region_entries(workspace, reach.run.job.state, list(exclude))
        chosen = replace(
            warps.default_settings(workspace),
            smoothness_um=float(smoothness_um),
            atlas_image=str(atlas_image),
            stain_metric=str(metric),
            stain_edges=bool(edges),
            detail=str(detail),
            structures=regions,
            exclude=left_out,
        )
        resolve_image(workspace.atlas, str(chosen.atlas_image))
    except (TypeError, ValueError) as exc:
        raise Refused(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
    fitted = warps.fit_record(
        reach.run.job,
        workspace,
        record.id,
        chosen,
        start=start,
        mask=label,
        marked=bool(marked),
        section_image=str(section_image),
        weights=weights,
        atlas_excluded=left_out_pixels,
    )
    native_xy = np.stack(composed_native_grid(fitted, 1), axis=-1).astype(np.float64)
    settings = {
        "restrict_to": list(regions),
        "exclude": list(left_out),
        "section_image": str(section_image),
        "atlas_image": str(atlas_image),
        "mask": label,
        "smoothness_um": float(smoothness_um),
        "metric": str(metric),
        "edges": bool(edges),
        "detail": str(detail),
        "marked": bool(marked),
    }
    meta = {
        "engine": "fireants",
        "start": start,
        "runtime_s": round(float(fitted.engine.get("runtime_s", 0.0)), 1),
    }
    held = fitted.provenance
    return map_proposal(
        reach,
        record,
        native_xy,
        note=note or "FireANTs SyN, settings of the caller's",
        meta=meta,
        weights=fitted.weights,
        settings=settings,
        start=start,
        engine_settings=dict(fitted.engine.get("native_parameters") or {}),
        engine_version=str(fitted.engine.get("version") or ""),
        provenance={key: held.get(key) for key in ("inputs", "estimated")},
        digest=digest,
    )


def _elastix(
    reach: Reach,
    record: SectionRecord,
    *,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    mask: Any = "none",
    atlas_mask: Any = None,
    edges: bool = True,
    marked: bool = True,
    note: str = "",
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    digest: str,
) -> Proposal:
    """Run the Elastix affine on *record*, at a candidate plane when one is
    given, and return its transform as a proposal at that plane."""
    from langslice.tools.fitting.affine_fit import elastix_fit

    label, weights = _section_mask(mask, record)
    fitted = elastix_fit(
        reach.run.job,
        reach.run.workspace,
        record.id,
        restrict_to=list(restrict_to),
        exclude=list(exclude),
        atlas_image=str(atlas_image),
        mask=label,
        marked=bool(marked),
        section_image=str(section_image),
        edges=bool(edges),
        position_mm=position_mm,
        angles=angles,
        weights=weights,
        atlas_excluded=_atlas_left_out(reach, record, atlas_mask),
    )
    read = fitted.inputs
    resolved, inputs = atlas_image, None
    if read is not None:
        resolved, inputs = read.atlas_image_resolved, read.payload()
    proposal = params_proposal(
        reach,
        record,
        fitted.params,
        note=note or "Elastix affine, settings of the caller's",
        digest=digest,
        fit={
            "engine": "elastix",
            "restrict_to": list(fitted.report.get("include") or ()),
            "exclude": list(fitted.report.get("exclude") or ()),
            "atlas_image": resolved,
            "section_image": str(section_image),
            "edges": bool(edges),
            "marked": bool(marked),
            "mask": label,
            "inputs": inputs,
            "position_mm": record.position_mm if position_mm is None else float(position_mm),
            "angles": list(record.angles if angles is None else angles),
        },
    )
    return proposal.at(position_mm=position_mm, angles=angles)


ELASTIX = "elastix_affine"
FIREANTS = "fireants_syn"


def fit_proposal(
    reach: Reach,
    record: SectionRecord,
    engine: str,
    *,
    restrict_to: Sequence[str],
    exclude: Sequence[str],
    section_image: str,
    atlas_image: str,
    mask: Any,
    edges: bool,
    marked: bool,
    note: str,
    smoothness_um: float | None,
    metric: str | None,
    detail: str | None,
    start: str | None,
    position_mm: float | None,
    angles: Sequence[float] | None,
    atlas_mask: Any = None,
) -> Proposal:
    """Run the native *engine* on *record* and return its result as a
    proposal with the digest of the section as the fit found it
    (``Section.fit`` says what each setting is). ``BAD_ARGUMENT`` for an
    engine that is neither native one, or a setting the engine does not take."""
    digest = digest_now(reach, record)
    if engine == ELASTIX:
        _only(FIREANTS, smoothness_um=smoothness_um, metric=metric, detail=detail, start=start)
        return _elastix(
            reach,
            record,
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=mask,
            atlas_mask=atlas_mask,
            edges=edges,
            marked=marked,
            note=note,
            position_mm=position_mm,
            angles=None if angles is None else (float(angles[0]), float(angles[1])),
            digest=digest,
        )
    if engine == FIREANTS:
        _only(ELASTIX, position_mm=position_mm, angles=angles)
        return _fireants(
            reach,
            record,
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=mask,
            atlas_mask=atlas_mask,
            smoothness_um=80.0 if smoothness_um is None else float(smoothness_um),
            metric=metric or "mutual_information",
            edges=edges,
            detail=detail or "standard",
            start=start or "linear",
            marked=marked,
            note=note,
            digest=digest,
        )
    raise Refused(
        RefusalCode.BAD_ARGUMENT,
        f"engine is {ELASTIX!r} or {FIREANTS!r}, the engines that give a proposal; got {engine!r}",
    )


def _only(engine: str, **given: object) -> None:
    """Refuse a setting that only *engine* takes when the other one is run."""
    named = [name for name, value in given.items() if value is not None]
    if named:
        raise Refused(RefusalCode.BAD_ARGUMENT, f"only {engine} takes {', '.join(named)}")
