"""An engine of the caller's own, on LangSlice's inputs and outputs: ``custom``.

LangSlice prepares a fit as it does for its own engines (the section and the
placed atlas on one grid, masks, edges, restricted and excluded regions,
marked damage) and hands it to the caller's *solver* as a
:class:`~langslice.engines._shared.pair.FitPair`; the solver returns a
displacement field (a deformation) or a matrix (an affine), and LangSlice
carries it back onto the section and the atlas as a proposal, nothing written.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.fits.deformable.building import EngineResult
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines._elastix.fit import elastix_settings
from langslice.engines._fireants.api import fireants_proposal
from langslice.engines._shared.affine import AffineResult, affine_fit
from langslice.engines._shared.candidates import (
    atlas_left_out,
    candidate_planes,
    fit_each,
    for_section,
    mask_for,
    section_mask,
    start_params,
)
from langslice.engines._shared.channels import channels_of
from langslice.engines._shared.pair import FitPair
from langslice.library.proposal import digest_now, params_proposal

if TYPE_CHECKING:
    from langslice.core.fits.deformable.building import PreparedFit
    from langslice.core.fits.deformable.settings import FitSettings
    from langslice.library.proposal import Proposal
    from langslice.library.proposals import Proposals
    from langslice.library.section import Section

KINDS = ("deformation", "affine")


def field_result(pair: FitPair, out: Any, name: str, runtime_s: float) -> EngineResult:
    """A solver's deformation as LangSlice takes it: an
    :class:`~langslice.core.fits.deformable.building.EngineResult` as it is,
    or a ``(rows, cols, 2)`` field of millimetres on *pair*'s grid, its
    inverse computed."""
    from langslice.core.fits.deformable.inversion import invert_px

    if isinstance(out, EngineResult):
        return out
    field = np.asarray(out, dtype=np.float32)
    rows, cols = pair.fixed.shape
    if field.shape != (rows, cols, 2) or not np.isfinite(field).all():
        raise ValueError(
            f"a deformation is a finite ({rows}, {cols}, 2) field of millimetres on the "
            f"fit's grid; got {field.shape}"
        )
    spacing = np.asarray(pair.spacing_mm, dtype=np.float32)
    inverse = invert_px(field / spacing, -field / spacing) * spacing
    return EngineResult(
        field_mm=np.ascontiguousarray(field),
        inverse_field_mm=np.ascontiguousarray(inverse, dtype=np.float32),
        inverse_source="inverted",
        native_parameters={"solver": name},
        runtime_s=runtime_s,
        engine_version=name,
    )


def affine_result(out: Any, name: str, runtime_s: float) -> AffineResult:
    """A solver's affine as LangSlice takes it: an
    :class:`~langslice.engines._shared.affine.AffineResult` as it is, or the
    3x3 (or 2x3) matrix in the grid's millimetres."""
    if isinstance(out, AffineResult):
        return out
    matrix = np.asarray(out, dtype=np.float64)
    if matrix.shape == (2, 3):
        matrix = np.vstack([matrix, [0.0, 0.0, 1.0]])
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("an affine is a finite 3x3 (or 2x3) matrix of the grid's millimetres")
    return AffineResult(
        matrix_mm=matrix,
        native_parameters={"solver": name},
        runtime_s=runtime_s,
        engine_version=name,
    )


def _solved(section: Section, solver: Callable[[FitPair], Any], prepared: PreparedFit) -> Any:
    if prepared.inputs is None:
        raise ValueError("this fit prepared no images")
    pair = FitPair(section, prepared.inputs, prepared)
    began = time.perf_counter()
    return pair, solver(pair), time.perf_counter() - began


def custom_affine_proposal(
    section: Section,
    solver: Callable[[FitPair], Any],
    *,
    name: str,
    start: Any = None,
    mask: Any = None,
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    edges: bool = True,
    marked: bool = True,
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    channels: Any = None,
) -> Proposal:
    """*solver*'s affine of *section*, at a candidate plane when one is given,
    as a transform proposal there."""
    reach = section.reach
    record = reach.records.get(section.id)
    digest = digest_now(reach, record)
    workspace = reach.run.workspace
    label, weights = section_mask(mask, section)

    def settings_of(include: Sequence[str], dropped: Sequence[str], resolved: str) -> FitSettings:
        return elastix_settings(include, dropped, resolved, workspace.brain_scale, edges)

    def fit(prepared: PreparedFit) -> AffineResult:
        _pair, out, runtime = _solved(section, solver, prepared)
        return affine_result(out, name, runtime)

    fitted = affine_fit(
        reach.run.job,
        workspace,
        record.id,
        label=name,
        settings_of=settings_of,
        fit=fit,
        restrict_to=list(restrict_to),
        exclude=list(exclude),
        atlas_image=str(atlas_image),
        mask=label,
        marked=bool(marked),
        section_image=str(section_image),
        position_mm=position_mm,
        angles=angles,
        weights=weights,
        atlas_excluded=atlas_left_out(reach, record, atlas_mask, position_mm, angles),
        start=start_params(start, section),
        channels=channels_of(channels),
    )
    read = fitted.inputs
    proposal = params_proposal(
        reach,
        record,
        fitted.params,
        note=f"{name}, the caller's engine",
        digest=digest,
        fit={
            "engine": name,
            "restrict_to": list(fitted.report.get("include") or ()),
            "exclude": list(fitted.report.get("exclude") or ()),
            "atlas_image": str(atlas_image) if read is None else read.atlas_image_resolved,
            "section_image": str(section_image),
            "edges": bool(edges),
            "marked": bool(marked),
            "mask": label,
            "channels": [channel.payload() for channel in channels_of(channels)],
            "inputs": None if read is None else read.payload(),
            "position_mm": record.position_mm if position_mm is None else float(position_mm),
            "angles": list(record.angles if angles is None else angles),
        },
    )
    return proposal.at(position_mm=position_mm, angles=angles)


@plain_numbers
def custom(
    sections: Any,
    solver: Callable[[FitPair], Any],
    *,
    kind: str = "deformation",
    name: str = "custom",
    at: Any = None,
    start: Any = None,
    mask: Any = None,
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    edges: bool = True,
    marked: bool = True,
    detail: str = "standard",
    channels: Any = None,
    at_once: int = 1,
) -> Proposals:
    """An engine of your own over sections, on LangSlice's inputs and
    outputs, as proposals not written.

    For each section LangSlice prepares the fit as for its own engines and
    calls ``solver(pair)`` with a :class:`~langslice.engines._shared.pair.FitPair`
    (``pair.fixed`` the section image, ``pair.moving`` the atlas placed on
    it, ``fixed_mask``, ``moving_mask``, the edge channels, ``pair.channels``
    (the pairs *channels* names, prepared as ``fixed`` and ``moving`` are,
    as :func:`langslice.engines.fireants` takes them), ``spacing_mm``,
    ``origin_mm``; ``pair.section_on_grid(array)`` and
    ``pair.atlas_on_grid(name_or_native_array)`` bring images of your own
    onto the grid). *solver* runs in your process: any library, your own
    torch, Elastix with any parameters.

    *kind* ``deformation``: the solver returns a ``(rows, cols, 2)`` field of
    millimetres, the moving image read at ``x + u(x)`` to match the fixed
    image at ``x`` (or an ``EngineResult``); *start* ``linear`` fits on the
    linear placement, ``current`` on top of the deformation the section
    holds; *detail* (``coarse``, ``standard``, ``fine``) sets the grid's
    pixel size. *kind* ``affine``: the solver returns the 3x3 matrix taking a
    fixed point (the grid's millimetres) to where the moving image is read
    (``pair.px_to_mm @ M @ inv(pair.px_to_mm)`` for a pixel matrix ``M``);
    *at* and *start* are :func:`langslice.engines.elastix`'s. *mask*,
    *atlas_mask*, *restrict_to*, *exclude*, *section_image*, *atlas_image*
    (an image added with ``job.atlas.add_image`` too), *edges* and *marked*
    are as for :func:`langslice.engines.elastix`. *name* names the engine in
    the proposals. *at_once* sections run together on threads, so a solver
    that waits on the GPU (``langslice.plugin_api.gpu_turn``) fits a stack
    side by side as :func:`langslice.engines.fireants` does; the solver must
    be safe to call from several threads. A section whose solver raises is in
    ``.failed``."""
    if kind not in KINDS:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"kind is one of {list(KINDS)}; got {kind!r}")
    if not callable(solver):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "solver is a function of a FitPair")
    held_channels = channels_of(channels)
    if kind == "affine":
        planes = candidate_planes(at)

        def fit_affine(section: Section, position: float | None, angles: Any) -> Proposal:
            return custom_affine_proposal(
                section,
                solver,
                name=name,
                start=start,
                mask=mask_for(mask, section),
                atlas_mask=atlas_mask if atlas_mask is None else for_section(atlas_mask, section),
                restrict_to=restrict_to,
                exclude=exclude,
                section_image=section_image,
                atlas_image=atlas_image,
                edges=edges,
                marked=marked,
                position_mm=position,
                angles=None if angles is None else (float(angles[0]), float(angles[1])),
                channels=held_channels,
            )

        return fit_each(sections, planes, fit_affine, at_once=int(at_once))
    if at is not None:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, "a deformation fits at the section's own plane"
        )

    def fit_warp(section: Section, _position: float | None, _angles: Any) -> Proposal:
        def runner(prepared: PreparedFit) -> EngineResult:
            pair, out, runtime = _solved(section, solver, prepared)
            return field_result(cast("FitPair", pair), out, name, runtime)

        return fireants_proposal(
            section,
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=mask_for(mask, section),
            atlas_mask=atlas_mask if atlas_mask is None else for_section(atlas_mask, section),
            edges=edges,
            detail=detail,
            start="linear" if start is None else str(start),
            marked=marked,
            runner=runner,
            engine=name,
            channels=held_channels,
        )

    return fit_each(sections, [(None, None)], fit_warp, at_once=int(at_once))
