"""STalign's plane search as a script calls it: what ``langslice.engines.stalign_plane`` returns."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langslice.core.atlas.planes import SlicePlane
from langslice.engines.elastix import ElastixAffineRegistration
from langslice.engines.registration import matched_fraction, plane_of, planes_near, register
from langslice.job.proposals import Failed, Proposals
from langslice.job.section import Section


@dataclass(frozen=True)
class SearchFit:
    """The plane search: the in-plane fit at each candidate plane, Elastix's affine at
    ``resolutions`` levels of ``iterations`` steps (lighter than its defaults: a candidate is
    ranked, not kept), and the rounds of candidates, each ``(shift_mm, tilt_deg)``: shifts of minus
    that, 0 and that, and tilts likewise in pitch and yaw, about the winner of the round before (the
    first about the written placement, STalign's grid).
    """

    resolutions: int = 2
    iterations: int = 150
    rounds: tuple[tuple[float, float], ...] = ((0.3, 6.0), (0.1, 2.0), (0.033, 0.67))


SEARCH_FIT = SearchFit()


def plane_proposals(sections: list[Section], section_image: Any, atlas_image: Any) -> Proposals:
    """Each section's searched plane as a proposal not written, and each section the search failed
    on (its first refused candidate).
    """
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
