"""STalign as a script calls it: ``langslice.engines.stalign`` and ``stalign_plane``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.landmarks import section_pairs
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.blocks import extra_tuple
from langslice.engines.candidates import sections_of
from langslice.job.proposals import Failed, Proposals
from langslice.job.section import Section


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
    """STalign's LDDMM on each section at its written placement, as deformation proposals not
    written. It is ``register(sections, method, fixed=section_image, moving=atlas_image,
    moving_mask=<the
    section's damage left out>, initial_transform=<"current" on a bent section>,
    preprocess=StalignPreparation().steps)`` with a ``LDDMMRegistration`` per section; call that
    with your own fixed image, levels (``StalignPreparation(slide=, tissue=)``) or steps to change a
    stage. *extra_images* are further section images stacked on the fixed image as channels.
    *sorting* ``classic`` is STalign's own, ``em`` estimates the match spread (*artifact* adds the
    artifact class), ``none`` sorts nothing, plain LDDMM (``StalignSorting``); *match_sd*,
    *background_sd* and *artifact_sd* are the classes' spreads (``sigmaM``, ``sigmaB``, ``sigmaA``;
    None is STalign's 1, 2 and 5), *background_mean* and *artifact_mean* fix a class's brightness
    (None estimates it). *fit* ``warp`` bends the atlas on the section's placement (and on the
    deformation it holds); ``both`` refits the affine with the warp, as STalign runs by default, and
    proposes the whole map as the deformation (a section holding a deformation is refused: fit
    ``warp`` on it). With *landmarks* the section's landmark pairs on its current plane pull the fit
    (STalign's point term, *landmark_sd_um* its ``sigmaP``); a section without pairs, or holding a
    deformation, is refused. One section after another, in this process; a section that cannot be
    fitted is in ``.failed``.
    """
    from langslice.engines.lddmm.engine import LDDMMRegistration
    from langslice.engines.registration import register
    from langslice.engines.stain import StalignPreparation
    from langslice.engines.stalign_fit.settings import FITS, SORTING_METHODS, Options
    from langslice.engines.stalign_fit.sorting import StalignSorting

    if fit not in FITS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}"
        )
    if sorting not in SORTING_METHODS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"sorting is one of {', '.join(SORTING_METHODS)}; got {sorting!r}",
        )
    extra = extra_tuple(section_image, extra_images)
    spreads = (
        1.0 if match_sd is None else float(match_sd),
        2.0 if background_sd is None else float(background_sd),
        5.0 if artifact_sd is None else float(artifact_sd),
    )
    held = sections_of(sections)
    ready = [section for section in held if _refusal(section, fit, landmarks) is None]
    refused = [
        Failed(section.id, None, None, refusal)
        for section in held
        if (refusal := _refusal(section, fit, landmarks)) is not None
    ]

    def stalign_lddmm(section: Section, plane: SlicePlane) -> LDDMMRegistration:
        mixture = (
            None
            if sorting == "none"
            else StalignSorting(
                sorting,
                spreads=spreads,
                artifact=bool(artifact),
                background_mean=background_mean,
                artifact_mean=artifact_mean,
            )
        )
        fixed_points, moving_points = (
            _landmark_points(section, plane) if landmarks else (None, None)
        )
        return LDDMMRegistration(
            kernel_um=float(kernel_um),
            displacement_um=float(displacement_um),
            iterations=int(iterations),
            matching_sd=spreads[0],
            mixture=mixture,
            starting_weight=1.0 if mixture is None else mixture.starting_weight,
            refit_affine=fit == "both",
            fixed_points=fixed_points,
            moving_points=moving_points,
            landmark_sd_um=float(landmark_sd_um),
            device=Options().device,
        )

    made = (
        register(
            ready,
            stalign_lddmm,
            fixed=[section_image, *extra] if extra else section_image,
            moving=atlas_image,
            moving_mask=_undamaged,
            initial_transform=lambda section, _plane: "current" if section.deformation else None,
            preprocess=StalignPreparation().steps,
        )
        if ready
        else Proposals((), ())
    )
    return Proposals(made.items, (*refused, *made.failed))


def _refusal(section: Section, fit: str, landmarks: bool) -> RefusedError | None:
    """Why STalign cannot fit *section* as asked; None when it can."""
    record = section.reach.records.get(section.id)
    if record.transform is None:
        return RefusedError(RefusalCode.PRECONDITION, "the section needs a transform first")
    if fit == "both" and section.deformation:
        return RefusedError(
            RefusalCode.PRECONDITION,
            'fit "both" would refit the transform, which clears the section\'s deformation; '
            'fit "warp" to bend on top of it',
        )
    if landmarks and section.deformation:
        return RefusedError(
            RefusalCode.PRECONDITION,
            f"{section.id} holds a deformation, and landmarks pull a fit from its placement: "
            "fit without landmarks, or clear the deformation first",
        )
    if landmarks and not [pair for pair in section_pairs(record) if not pair.stale]:
        return RefusedError(
            RefusalCode.PRECONDITION,
            f"{section.id} has no landmark pairs on its current plane: place pairs, "
            "or fit without landmarks",
        )
    return None


def _undamaged(section: Section, _plane: SlicePlane) -> np.ndarray | None:
    """The native plane's pixels outside the section's marked damage and its margin."""
    zone = section.frame(atlas=("annotation",)).damage_zone
    return None if zone is None else ~zone


def _landmark_points(section: Section, plane: SlicePlane) -> tuple[np.ndarray, np.ndarray]:
    """The section's landmark pairs on its current plane: the section end in its millimetres, the
    atlas end in atlas micrometres."""
    from langslice.core.geometry.affine import orientation_fractions
    from langslice.core.geometry.landmarks import transform
    from langslice.job.atlas import Atlas

    record = section.reach.records.get(section.id)
    pairs = [pair for pair in section_pairs(record) if not pair.stale]
    width, height = section.fit_size
    fractions = [pair.section_fraction_xy for pair in pairs]
    grid_px = (
        transform(orientation_fractions(record.rotation_deg, record.flip), fractions)
        * np.array([width, height])
        - 0.5
    )
    native = np.array([pair.atlas_native_xy for pair in pairs], np.float64)
    plane_image = Atlas(section.reach.run, section.reach.records).reslice(plane, "annotation")
    return grid_px * section.mm_per_px, plane_image.index_to_physical(native)


@plain_numbers
def stalign_plane(
    sections: Any,
    *,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
) -> Proposals:
    """STalign's plane search for each section, on LangSlice's stages: the section registered in
    plane (Elastix's affine from its written placement) at each of STalign's 27 candidate planes
    about its own (tilts of -6, 0 and 6 degrees in pitch and yaw, shifts of -300, 0 and 300 um;
    ``planes_near``), each scored by the share of the section image's variance the atlas image
    explains under it (``matched_fraction``), the best searched again on grids three and nine times
    finer about it; as proposals not written. Each holds at the plane found
    (``proposal.at_position_mm`` and its own ``proposal.at_angles``; ``proposal.picture()`` draws
    the section there): writing it moves the section to that position and those angles with its
    in-plane transform (``section.placed_at(proposal.at_position_mm)`` writes the position alone). A
    plane at the edge of the grid may lie beyond it: search again from there. The same search with
    another method or score is ``register(sections, method,
    at=planes_near).best_per_section(score)``. A section the search failed on is in ``.failed``.
    """
    from langslice.engines.stalign_fit.plane import plane_proposals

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
    """STalign's ``LDDMM_3D_to_slice`` on LangSlice's ``LDDMMRegistration``, on each section alone
    from its written placement: the 3-D affine and the 3-D warp of the atlas together (STalign's
    plane pre-fit is ``stalign_plane``: run it and write its plane first where the plane is
    unknown). A section stays on one plane cut at the stack's angles, so each proposal is the fitted
    map read on the plane at the stack's angles through the tissue's fitted centre: a deformation
    held there (``at_position_mm``, ``at_angles``) that moves the section to that position when
    written. ``proposal.meta["off_plane_um"]`` says how far the tissue lies off that plane
    (``median``, ``max``) and ``meta["own_angles"]`` the angles of the plane that fits it best. One
    section after another, on the GPU when there is one; a section that cannot be fitted is in
    ``.failed``.
    """
    from langslice.engines.stalign_fit.settings import Options
    from langslice.engines.stalign_fit.slice3d import slice_proposals

    held = sections_of(sections)
    made, failed = slice_proposals(
        held[0].context(),
        Options().device,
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
