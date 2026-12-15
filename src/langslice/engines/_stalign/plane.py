"""STalign's plane search as a script calls it: what ``langslice.engines.stalign_plane`` returns.

Each section's plane is searched alone, as STalign 2.0's ``LDDMM_3D_to_slice``
pre-fit searches it (Clifton et al. 2023), on LangSlice's registration
stages: the section is registered in plane (Elastix's affine from its written
placement) at each of STalign's 27 candidate planes about its own (tilts of
-6, 0 and 6 degrees in pitch and yaw, shifts of -300, 0 and 300 um along the
slicing axis; :func:`~langslice.engines.registration.planes_near`), each fit
is scored by the share of the section image's variance the atlas image
explains under it (:func:`~langslice.engines.registration.matched_fraction`),
and the best plane is searched again on a grid three times finer about it.
"""

from __future__ import annotations

from dataclasses import dataclass

from langslice.engines._elastix.engine import ElastixAffineRegistration
from langslice.engines.registration import matched_fraction, plane_of, planes_near, register
from langslice.library.proposals import Proposals
from langslice.library.section import Section


@dataclass(frozen=True)
class SearchFit:
    """The in-plane fit at each candidate plane: Elastix's affine at
    ``resolutions`` levels of ``iterations`` steps (lighter than its
    defaults: a candidate is ranked, not kept as is); the fine grid's
    ``shifts_mm`` and ``tilts_deg`` about the coarse winner."""

    resolutions: int = 2
    iterations: int = 150
    shifts_mm: tuple[float, ...] = (-0.1, 0.0, 0.1)
    tilts_deg: tuple[float, ...] = (-2.0, 0.0, 2.0)


SEARCH_FIT = SearchFit()


def plane_proposals(sections: list[Section], section_image: str, atlas_image: str) -> Proposals:
    """Each section's searched plane as a proposal not written (its in-plane
    transform held at that plane), and each section the search failed on
    (its first refused candidate)."""
    method = ElastixAffineRegistration(
        resolutions=SEARCH_FIT.resolutions, iterations=SEARCH_FIT.iterations
    )
    score = matched_fraction(fixed=section_image, moving=atlas_image)
    tried = register(sections, method, fixed=section_image, moving=atlas_image, at=planes_near)
    found = {proposal.id: plane_of(proposal) for proposal in tried.best_per_section(score)}
    near = register(
        [section for section in sections if section.id in found],
        method,
        fixed=section_image,
        moving=atlas_image,
        at=lambda section: planes_near(
            found[section.id], shifts_mm=SEARCH_FIT.shifts_mm, tilts_deg=SEARCH_FIT.tilts_deg
        ),
    )
    best = near.best_per_section(score)
    kept = {proposal.id for proposal in best}
    failed = {}
    for miss in (*tried.failed, *near.failed):
        if miss.section not in kept:
            failed.setdefault(miss.section, miss)
    return Proposals(tuple(best), tuple(failed.values()))


__all__ = ["plane_proposals"]
