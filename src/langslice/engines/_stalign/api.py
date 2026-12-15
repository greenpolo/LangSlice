"""STalign as a script calls it: ``langslice.engines.stalign`` and ``stalign_plane``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langslice.core.plain import plain_numbers
from langslice.engines._shared.candidates import (
    sections_of,
)
from langslice.library.proposals import Failed, Proposals


@plain_numbers
def stalign(
    sections: Any,
    *,
    section_image: str = "preprocessed",
    extra_images: Sequence[str] = (),
    atlas_image: str = "nissl",
    kernel_um: float = 500.0,
    displacement_um: float = 94.0,
    sorting: str = "classic",
    artifact: bool = False,
    match_sd: float | None = None,
    background_sd: float | None = None,
    artifact_sd: float | None = None,
    background_mean: float | None = None,
    artifact_mean: float | None = None,
    iterations: int = 2000,
    fit: str = "warp",
    landmarks: bool = False,
    landmark_sd_um: float = 20.0,
) -> Proposals:
    """STalign's LDDMM on each section at its written placement, as
    deformation proposals not written (its own sorting weights travel with
    each proposal). *sorting* ``classic`` is STalign's own, ``em`` estimates
    the match spread (*artifact* adds the artifact class), ``none`` sorts
    nothing, plain LDDMM; *match_sd*, *background_sd* and *artifact_sd* are
    the classes' spreads (``sigmaM``, ``sigmaB``, ``sigmaA``; None is
    STalign's 1, 2 and 5), *background_mean* and *artifact_mean* fix a
    class's brightness (None estimates it). *fit* ``warp`` holds
    the section's transform and bends the atlas on it; ``both`` refits the
    affine with the warp, as STalign runs by default, and proposes the whole
    map as the deformation (a section holding a deformation is refused: fit ``warp`` on it). With
    *landmarks* the section's landmark pairs on its current plane pull the
    fit (STalign's point term, *landmark_sd_um* its ``sigmaP``); a section
    without pairs is refused. Every fit is LangSlice's ``LDDMMRegistration``
    with STalign's energy and steps. One section after another, in this
    process; a section that cannot be fitted is in ``.failed``."""
    from langslice.engines._shared.sorting import Sorting
    from langslice.engines._stalign.landing import proposals
    from langslice.engines._stalign.settings import Options

    held = sections_of(sections)
    made, failed = proposals(
        held[0].context(),
        Options().machine,
        [section.id for section in held],
        section_image=section_image,
        extra_images=list(extra_images),
        atlas_image=atlas_image,
        kernel_um=kernel_um,
        fit=fit,
        displacement_um=displacement_um,
        sorting=sorting,
        artifact=bool(artifact),
        spreads=Sorting(match_sd, background_sd, artifact_sd, background_mean, artifact_mean),
        iterations=iterations,
        landmarks=bool(landmarks),
        landmark_sd_um=float(landmark_sd_um),
    )
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )


@plain_numbers
def stalign_plane(
    sections: Any,
    *,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
) -> Proposals:
    """STalign's plane search for each section, on LangSlice's stages: the
    section registered in plane (Elastix's affine from its written placement)
    at each of STalign's 27 candidate planes about its own (tilts of -6, 0
    and 6 degrees in pitch and yaw, shifts of -300, 0 and 300 um;
    ``planes_near``), each scored by the share of the section image's
    variance the atlas image explains under it (``matched_fraction``), the
    best searched again on a grid three times finer about it; as position
    proposals not written. Each holds at the plane found
    (``proposal.at_position_mm`` and its own ``proposal.at_angles``;
    ``proposal.picture()`` draws the section there): writing it moves the
    section to that position and those angles with its in-plane transform
    (``section.placed_at(proposal.at_position_mm)`` writes the position
    alone). A plane at the edge of the grid may lie beyond it: search again
    from there. The same search with another method or score is
    ``register(sections, method, at=planes_near).best_per_section(score)``.
    A section the search failed on is in ``.failed``."""
    from langslice.engines._stalign.plane import plane_proposals

    return plane_proposals(sections_of(sections), section_image, atlas_image)


@plain_numbers
def stalign_3d(
    sections: Any,
    *,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    kernel_um: float = 500.0,
    displacement_um: float = 94.0,
    iterations: int = 2000,
) -> Proposals:
    """STalign's ``LDDMM_3D_to_slice`` on LangSlice's ``LDDMMRegistration``,
    on each section alone from its written placement: the 3-D affine and the
    3-D warp of the atlas together (STalign's plane pre-fit is
    ``stalign_plane``: run it and write its plane first where the plane is
    unknown). A section stays on one plane cut at the stack's
    angles, so each proposal is the fitted map read on the plane at the
    stack's angles through the tissue's fitted centre: a deformation held
    there (``at_position_mm``, ``at_angles``) that moves the section to that
    position when written. ``proposal.meta["off_plane_um"]`` says how far the
    tissue lies off that plane (``median``, ``max``) and ``meta["own_angles"]``
    the angles of the plane that fits it best. One section after another, on
    the GPU when there is one; a section that cannot be fitted is in
    ``.failed``."""
    from langslice.engines._stalign.settings import Options
    from langslice.engines._stalign.slice3d import slice_proposals

    held = sections_of(sections)
    made, failed = slice_proposals(
        held[0].context(),
        Options().machine,
        [section.id for section in held],
        section_image=section_image,
        atlas_image=atlas_image,
        kernel_um=kernel_um,
        displacement_um=displacement_um,
        iterations=iterations,
    )
    return Proposals(
        tuple(made),
        tuple(Failed(name, None, None, refusal) for name, refusal in failed),
    )
