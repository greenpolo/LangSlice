"""STalign's plane search as a script calls it: what ``langslice.engines.stalign_plane`` returns.

Each section's plane is searched alone, as STalign 2.0's ``LDDMM_3D_to_slice``
pre-fit searches it (Clifton et al. 2023), on LangSlice's registration
stages: the section is registered in plane (Elastix's affine from its written
placement) at each of STalign's 27 candidate planes about its own (tilts of
-6, 0 and 6 degrees in pitch and yaw, shifts of -300, 0 and 300 um along the
slicing axis; :func:`~langslice.engines.registration.planes_near`), each fit
is scored by the share of the section image's variance the atlas image
explains under it (:func:`~langslice.engines.registration.matched_fraction`),
and the best plane is searched again on grids three and nine times finer
about the winner of the round before (:class:`SearchFit`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langslice.core.atlas.planes import SlicePlane
from langslice.engines._elastix.engine import ElastixAffineRegistration
from langslice.engines.registration import matched_fraction, plane_of, planes_near, register
from langslice.library.proposals import Failed, Proposals
from langslice.library.section import Section


@dataclass(frozen=True)
class SearchFit:
    """The plane search: the in-plane fit at each candidate plane, Elastix's
    affine at ``resolutions`` levels of ``iterations`` steps (lighter than
    its defaults: a candidate is ranked, not kept as is), and the rounds of
    candidates, each ``(shift_mm, tilt_deg)``: shifts of minus that, 0 and
    that, and tilts likewise in pitch and yaw, about the winner of the round
    before (the first about the written placement, STalign's grid)."""

    resolutions: int = 2
    iterations: int = 150
    rounds: tuple[tuple[float, float], ...] = ((0.3, 6.0), (0.1, 2.0), (0.033, 0.67))


SEARCH_FIT = SearchFit()


def plane_proposals(sections: list[Section], section_image: str, atlas_image: str) -> Proposals:
    """Each section's searched plane as a proposal not written (its in-plane
    transform held at that plane), and each section the search failed on
    (its first refused candidate)."""
    method = ElastixAffineRegistration(
        resolutions=SEARCH_FIT.resolutions, iterations=SEARCH_FIT.iterations
    )
    score = matched_fraction(fixed=section_image, moving=atlas_image)
    found = {section.id: section.slice_plane for section in sections}
    failed: dict[str, Failed] = {}
    best = Proposals(())
    for shift_mm, tilt_deg in SEARCH_FIT.rounds:
        held = [section for section in sections if section.id in found]
        if not held:
            break
        tried = register(
            held,
            method,
            fixed=section_image,
            moving=atlas_image,
            at=_around(found, shift_mm, tilt_deg),
        )
        best = tried.best_per_section(score)
        found = {proposal.id: plane_of(proposal) for proposal in best}
        for miss in tried.failed:
            if miss.section not in found:
                failed.setdefault(miss.section, miss)
    return Proposals(tuple(best), tuple(failed.values()))


def _around(
    found: dict[str, SlicePlane], shift_mm: float, tilt_deg: float
) -> Callable[[Section], list[SlicePlane]]:
    """Each section's candidates of one round: the grid about its plane in *found*."""

    def planes(section: Section) -> list[SlicePlane]:
        return planes_near(
            found[section.id],
            shifts_mm=(-shift_mm, 0.0, shift_mm),
            tilts_deg=(-tilt_deg, 0.0, tilt_deg),
        )

    return planes


__all__ = ["plane_proposals"]
