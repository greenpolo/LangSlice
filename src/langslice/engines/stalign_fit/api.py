"""STalign as a script calls it: ``langslice.engines.stalign``, ``stalign_plane`` and
``stalign_3d``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.landmarks import section_pairs
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.blocks import atlas_of, extra_tuple, point_pairs_refusal
from langslice.engines.candidates import sections_of
from langslice.job.registration import Failed, Registrations
from langslice.job.section import Section

FITS = ("warp", "both")
MIXTURE_METHODS = ("classic", "em", "none")


@plain_numbers
def stalign(
    sections: Any,
    *,
    section_image: Any = "preprocessed",
    extra_images: Sequence[str] = (),
    atlas_image: Any = "nissl",
    kernel_um: float = 500.0,
    displacement_um: float = 94.0,
    mixture: str = "classic",
    artifact: bool = False,
    match_sd: float | None = None,
    background_sd: float | None = None,
    artifact_sd: float | None = None,
    background_mean: float | None = None,
    artifact_mean: float | None = None,
    iterations: int = 2000,
    fit: str = "warp",
    landmarks: Any = False,
    landmark_sd_um: float = 20.0,
    damage: bool = True,
) -> Registrations:
    """STalign's LDDMM on each section at its written placement, as deformation registrations not
    written.

    It is ``register(sections, method, fixed=section_image, moving=atlas_image,
    initial_transform=<"current" on a bent section>, preprocess=StalignPreprocessing().steps)``
    with a ``LDDMMRegistration`` per section; call that to change a stage (your own fixed image,
    ``StalignPreprocessing(slide=, tissue=)`` levels or steps).

    - *section_image*, *atlas_image*: names, or images of your own as ``register`` takes them.
    - *extra_images*: further section images stacked on the fixed image as channels.
    - *mixture*: STalign's EM weighting of the section's pixels (``StalignMixture``): ``classic``
      is STalign's own, ``em`` estimates the match spread (*artifact* adds the artifact class),
      ``none`` is plain LDDMM.
    - *match_sd*, *background_sd*, *artifact_sd*: the classes' spreads (``sigmaM``, ``sigmaB``,
      ``sigmaA``; None is STalign's 1, 2 and 5). *background_mean*, *artifact_mean*: a class's
      fixed brightness (None estimates it).
    - *fit*: ``warp`` bends the atlas on the placement and any deformation held; ``both`` refits
      the affine with the warp, as STalign does by default, and refuses a section that holds a
      deformation.
    - *landmarks*: pairs that pull the fit (STalign's point term, *landmark_sd_um* its ``sigmaP``).
      True takes each section's saved pairs on its current plane, and refuses a section without
      any. Or give your own: ``{section id: (section_xy, atlas_um)}``, ``section_xy`` ``(n, 2)``
      ``[x, y]`` pixels of the image file as stored (``to_atlas_um``'s grid; ``transform_points``
      or ``picture.to_section(..., grid="file")`` carry other pixels there) and ``atlas_um``
      ``(n, 3)`` atlas micrometres (``picture.atlas_um()`` under a picture's pixels; projected onto
      the section's plane), or
      ``(section_xy, atlas_um, sd_um)`` with each pair's own ``sigmaP`` (``(n,)``), so a pair you
      are surer of pulls harder. A section the dict leaves out fits without landmarks.
    - *damage*: as ``register``'s (the marked damage left out; False compares it).

    As many sections at once as the GPU has slots, one at a time without a GPU. A section that
    cannot be fitted is in ``.failed``.
    """
    from langslice.engines.devices import AUTO, parallel_fits
    from langslice.engines.lddmm.engine import LDDMMRegistration
    from langslice.engines.registration import register
    from langslice.engines.stain import StalignPreprocessing
    from langslice.engines.stalign_fit.mixture import StalignMixture

    if fit not in FITS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}"
        )
    if mixture not in MIXTURE_METHODS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"mixture is one of {', '.join(MIXTURE_METHODS)}; got {mixture!r}",
        )
    extra = extra_tuple(section_image, extra_images)
    spreads = (
        1.0 if match_sd is None else float(match_sd),
        2.0 if background_sd is None else float(background_sd),
        5.0 if artifact_sd is None else float(artifact_sd),
    )
    held = sections_of(sections)
    checked = [(section, _refusal(section, fit, landmarks)) for section in held]
    ready = [section for section, refusal in checked if refusal is None]
    refused = [
        Failed(section.id, None, None, refusal)
        for section, refusal in checked
        if refusal is not None
    ]

    def stalign_lddmm(section: Section, plane: SlicePlane) -> LDDMMRegistration:
        weighting = (
            None
            if mixture == "none"
            else StalignMixture(
                mixture,
                spreads=spreads,
                artifact=bool(artifact),
                background_mean=background_mean,
                artifact_mean=artifact_mean,
            )
        )
        fixed_points, moving_points, sd_um = _landmarks_of(
            section, plane, landmarks, float(landmark_sd_um)
        )
        return LDDMMRegistration(
            kernel_um=float(kernel_um),
            displacement_um=float(displacement_um),
            iterations=int(iterations),
            matching_sd=spreads[0],
            mixture=weighting,
            starting_weight=1.0 if weighting is None else weighting.starting_weight,
            refit_affine=fit == "both",
            fixed_points=fixed_points,
            moving_points=moving_points,
            landmark_sd_um=sd_um,
            device=AUTO,
        )

    made = (
        register(
            ready,
            stalign_lddmm,
            fixed=[section_image, *extra] if extra else section_image,
            moving=atlas_image,
            initial_transform=lambda section, _plane: "current" if section.deformation else None,
            preprocess=StalignPreprocessing().steps,
            at_once=parallel_fits(AUTO),
            damage=damage,
        )
        if ready
        else Registrations((), ())
    )
    return Registrations(made, [*refused, *made.failed])


def _refusal(section: Section, fit: str, landmarks: Any) -> RefusedError | None:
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
    if isinstance(landmarks, dict):
        return _own_pairs_refusal(section, landmarks.get(section.id))
    if landmarks and not [pair for pair in section_pairs(record) if not pair.stale]:
        return RefusedError(
            RefusalCode.PRECONDITION,
            f"{section.id} has no landmark pairs on its current plane: place pairs, "
            "or fit without landmarks",
        )
    return None


def _own_pairs_refusal(section: Section, given: Any) -> RefusedError | None:
    """Why *given* (a section's own pairs) cannot pull its fit; None when they can, or when the
    section has none given."""
    refusal = point_pairs_refusal(section, given, "sd_um")
    if refusal is not None or given is None or len(given) != 3:
        return refusal
    from langslice.engines.lddmm.engine import pair_sd

    try:
        pair_sd(given[2], len(given[0]))
    except ValueError as exc:
        return RefusedError(RefusalCode.BAD_ARGUMENT, f"{section.id}: {exc}")
    return None


def _landmarks_of(
    section: Section, plane: SlicePlane, landmarks: Any, sd_um: float
) -> tuple[np.ndarray | None, np.ndarray | None, float | np.ndarray]:
    """The fixed and moving points of the pairs that pull *section*'s fit (None, None without),
    and their ``sigmaP``: the saved pairs for True, the section's entry of a dict of its own."""
    if isinstance(landmarks, dict):
        given = landmarks.get(section.id)
        if given is None:
            return None, None, sd_um
        fixed_px = section.transform_points(
            np.asarray(given[0], dtype=np.float64), src="file", dst="fixed"
        )
        spread = np.asarray(given[2], dtype=np.float64) if len(given) == 3 else sd_um
        return fixed_px * section.spacing_mm, np.asarray(given[1], dtype=np.float64), spread
    if landmarks:
        fixed_points, moving_points = _landmark_points(section, plane)
        return fixed_points, moving_points, sd_um
    return None, None, sd_um


def _landmark_points(section: Section, plane: SlicePlane) -> tuple[np.ndarray, np.ndarray]:
    """The section's landmark pairs on its current plane: the section end in its millimetres, the
    atlas end in atlas micrometres."""
    from langslice.core.geometry.affine import orientation_fractions
    from langslice.core.geometry.landmarks import transform

    record = section.reach.records.get(section.id)
    pairs = [pair for pair in section_pairs(record) if not pair.stale]
    width, height = section.fixed_size
    fractions = [pair.section_fraction_xy for pair in pairs]
    grid_px = (
        transform(orientation_fractions(record.rotation_deg, record.flip), fractions)
        * np.array([width, height])
        - 0.5
    )
    native = np.array([pair.atlas_native_xy for pair in pairs], np.float64)
    plane_image = atlas_of(section).reslice(plane, "annotation")
    return grid_px * section.spacing_mm, plane_image.index_to_physical(native)


@plain_numbers
def stalign_plane(
    sections: Any,
    *,
    section_image: Any = "preprocessed",
    atlas_image: Any = "nissl",
    damage: bool = True,
) -> Registrations:
    """STalign's plane search for each section, as registrations not written.

    Each section is registered in plane (Elastix's affine from its written placement) at STalign's
    27 candidate planes about its own (pitch and yaw -6, 0, 6 degrees; shifts -300, 0, 300 um;
    ``planes_near``), scored by ``matched_fraction``, and the best searched again on grids three
    and nine times finer. Each registration holds at its plane (``at_position_mm``, ``at_angles``):
    writing it moves the section there with its in-plane transform
    (``section.placed_at(registration.at_position_mm)`` writes the position alone). A plane at the
    grid's edge may lie beyond it: search again from there. Another method or score is
    ``register(sections, method, at=planes_near)`` with the best of each section's candidates by
    ``score``. *section_image* and
    *atlas_image* are names or images of your own as ``register`` takes them (an atlas image of
    your own is a volume on the atlas grid or a callable ``f(section, plane)``, since each
    candidate plane reads it again). *damage* is ``register``'s, for the fits and the score. A
    failed section is in ``.failed``.
    """
    from langslice.engines.stalign_fit.plane import plane_registrations

    return plane_registrations(sections_of(sections), section_image, atlas_image, damage=damage)


@plain_numbers
def stalign_3d(
    sections: Any,
    *,
    section_image: Any = "preprocessed",
    atlas_image: Any = "nissl",
    kernel_um: float = 500.0,
    displacement_um: float = 94.0,
    iterations: int = 2000,
    damage: bool = True,
) -> Registrations:
    """STalign's ``LDDMM_3D_to_slice`` on each section alone, from its written placement: the 3-D
    affine and 3-D warp of the atlas fitted together. Run :func:`stalign_plane` and write its
    plane first where the plane is unknown.

    Each registration is the fitted map read on the plane at the stack's angles through the tissue's
    fitted centre, a deformation held there (``at_position_mm``, ``at_angles``) that moves the
    section to that position when written. ``meta["off_plane_um"]`` says how far the tissue lies
    off that plane (``median``, ``max``) and ``meta["own_angles"]`` the angles of the plane that
    fits it best. *section_image* is a name or an image of your own as ``register`` takes it,
    *atlas_image* a name or a volume of your own on the atlas grid. One section after another, on
    the GPU when there is one; a section that cannot be fitted is in ``.failed``. *damage* leaves
    the section's marked damage and its margin, where its placement lays them, out of the fit;
    False compares them too.
    """
    from langslice.engines.devices import AUTO
    from langslice.engines.stalign_fit.slice3d import slice_registrations

    held = sections_of(sections)
    made, failed = slice_registrations(
        held[0].context(),
        AUTO,
        [section.id for section in held],
        section_image=section_image,
        atlas_image=atlas_image,
        kernel_um=kernel_um,
        displacement_um=displacement_um,
        iterations=iterations,
        damage=damage,
    )
    return Registrations(
        tuple(made),
        tuple(Failed(name, None, None, refusal) for name, refusal in failed),
    )
