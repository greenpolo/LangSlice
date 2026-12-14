"""The Elastix affine as a script calls it: ``langslice.engines.elastix``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from langslice.core.plain import plain_numbers
from langslice.engines._elastix.script_fit import elastix_fit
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
from langslice.library.proposal import digest_now, params_proposal

if TYPE_CHECKING:
    from langslice.library.proposal import Proposal
    from langslice.library.proposals import Proposals
    from langslice.library.section import Section


def elastix_proposal(
    section: Section,
    *,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    mask: Any = None,
    atlas_mask: Any = None,
    edges: bool = True,
    marked: bool = True,
    position_mm: float | None = None,
    angles: tuple[float, float] | None = None,
    start: Any = None,
    parameters: Any = None,
    transform: str = "affine",
    channels: Any = None,
) -> Proposal:
    """Run the Elastix affine on *section*, at a candidate plane when one is
    given, and return its transform as a proposal at that plane, with the
    digest of the section as the fit found it."""
    reach = section.reach
    record = reach.records.get(section.id)
    digest = digest_now(reach, record)
    label, weights = section_mask(mask, section)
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
        atlas_excluded=atlas_left_out(reach, record, atlas_mask, position_mm, angles),
        start=start_params(start, section),
        parameters=parameters,
        transform=str(transform),
        channels=channels_of(channels),
    )
    read = fitted.inputs
    resolved, inputs = atlas_image, None
    if read is not None:
        resolved, inputs = read.atlas_image_resolved, read.payload()
    proposal = params_proposal(
        reach,
        record,
        fitted.params,
        note="Elastix affine, settings of the caller's",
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
            "transform": str(transform),
            "parameters": dict(parameters or {}),
            "channels": [channel.payload() for channel in channels_of(channels)],
            "inputs": inputs,
            "position_mm": record.position_mm if position_mm is None else float(position_mm),
            "angles": list(record.angles if angles is None else angles),
        },
    )
    return proposal.at(position_mm=position_mm, angles=angles)


@plain_numbers
def elastix(
    sections: Any,
    *,
    at: Any = None,
    mask: Any = None,
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    edges: bool = True,
    marked: bool = True,
    start: Any = None,
    parameters: Any = None,
    transform: str = "affine",
    channels: Any = None,
) -> Proposals:
    """The Elastix affine of each section at each candidate plane, from the
    section's current transform (or *start*), as transform proposals not
    written.

    *sections* is a ``Section`` or a list of them; *at* is None (each
    section's own plane), a position in millimetres or several, ``(position_mm,
    (pitch_deg, yaw_deg))`` pairs, or ``job.atlas.planes(...)``: every
    section is fitted at every plane, and each proposal holds there
    (``proposal.at_position_mm``, ``proposal.picture()``); keep one by writing
    it with ``section.placed_at(position_mm)``. *mask* is what the fit
    compares of the section (a ``SectionMask`` or a fit-grid array),
    *atlas_mask* what it compares of the atlas (an ``AtlasMask`` or a bool
    array on the native plane); a dict ``{section id: mask}`` gives each
    section its own; the rest are the fit's
    settings: *restrict_to* fits these regions'
    neighbourhood only (``"<acronym>:left"`` for one side), *exclude* leaves
    regions out, *atlas_image* ``"nissl"`` is the atlas's Nissl image where
    it has one, *marked* False leaves the section's marked damage in the fit.
    *start* is where each fit starts in place of the section's transform (a
    transform proposal, a 2x3 fit-grid to native map, or a dict of them by
    section id). *transform* is ``affine``, ``similarity`` or ``rigid``;
    *parameters* sets any key of Elastix's parameter map
    (``{"MaximumNumberOfIterations": 2000, "Metric":
    "AdvancedNormalizedCorrelation", "NumberOfResolutions": 5}``; a list
    gives one value per resolution or metric), over LangSlice's own; the
    proposal's ``fit`` records the map Elastix ran. *channels* adds pairs of
    images compared besides *section_image* and *atlas_image*, as
    :func:`langslice.engines.fireants` takes them: each pair one more metric
    of Elastix's at its weight (mutual information, or
    ``AdvancedNormalizedCorrelation`` for ``local_correlation`` and
    ``AdvancedMeanSquares`` for ``mean_squares``). A deformation of
    Elastix's is :func:`elastix_warp`. A candidate that fails is in
    ``.failed`` with its refusal; the others are still returned."""
    planes = candidate_planes(at)
    held_channels = channels_of(channels)

    def fit(section: Section, position: float | None, angles: Any) -> Proposal:
        return elastix_proposal(
            section,
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=mask_for(mask, section),
            atlas_mask=atlas_mask if atlas_mask is None else for_section(atlas_mask, section),
            edges=edges,
            marked=marked,
            position_mm=position,
            angles=None if angles is None else (float(angles[0]), float(angles[1])),
            start=start,
            parameters=parameters,
            transform=transform,
            channels=held_channels,
        )

    return fit_each(sections, planes, fit)
