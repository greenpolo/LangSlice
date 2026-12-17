"""emlddmm as a script calls it: ``langslice.engines.emlddmm`` and ``emlddmm_plane``, each one
:class:`StackLDDMMRegistration` of the job's atlas image to the stack of the sections, read back
as proposals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import blocks
from langslice.engines.atlas_average import averaged_image
from langslice.engines.candidates import mask_for, section_mask, sections_of
from langslice.engines.devices import on_gpu, resolve_device
from langslice.engines.emlddmm_fit.settings import (
    EXAMPLE,
    FITS,
    OPTIONS,
    atlas_step_scale,
    check_iterations,
)
from langslice.engines.emlddmm_fit.stack import (
    Ask,
    Lattice,
    Stack,
    build_stack,
    expand,
    lattice_of,
    volume,
    weights_on_grid,
)
from langslice.engines.lddmm.stack import VERSION, SliceAffineTransform, StackLDDMMRegistration
from langslice.job.context import ToolContext
from langslice.job.proposal import Proposal
from langslice.job.proposals import Failed, Proposals
from langslice.runtime import executor

SORTING_NAMES = ("match_sd", "background_sd", "artifact_sd", "background_mean", "artifact_mean")


@plain_numbers
def emlddmm(
    sections: Any,
    slot_um: float,
    *,
    section_image: str = "preprocessed",
    extra_images: Sequence[str] = (),
    atlas_image: str = "nissl",
    mask: Any = None,
    kernel_um: float = 500.0,
    warp_freedom: float = 10000.0,
    iterations: int = 100,
    match_sd: float | None = None,
    background_sd: float | None = None,
    artifact_sd: float | None = None,
    background_mean: float | None = None,
    artifact_mean: float | None = None,
    fit: str = "warp",
    out_of_plane: bool = False,
    plane: str = "held",
) -> Proposals:
    """emlddmm's joint fit of the placed *sections* (``slice_matching``: one 3-D affine, each
    section's rigid motion in its plane and, with the warp, one 3-D warp), at their written
    transforms, proposed per section and not written (*slot_um* is the slot grid along the slicing
    axis: the section thickness, or about half the interval between neighbours). *fit* ``warp``
    holds each section's motion and proposes its cut of the warp as its deformation; ``transform``
    fits the motions alone and proposes each as the section's transform (folded into the
    deformation of a section that holds one); ``both`` fits them together and proposes the whole
    map as the deformation. *out_of_plane* lets the warp move points along the slicing axis too
    (emlddmm's default); each section keeps the part in its plane, and
    ``proposal.meta["off_plane_um"]`` says how far the map lies off it. *plane* ``held`` keeps the
    stack's plane (``lock_slice_axis``); ``free`` fits it too, with ``fit`` ``both``: each proposal
    is the section's map on the stack's found plane, a deformation held there (``at_position_mm``,
    ``at_angles``) that moves the section when written (the stack's angles go in the same
    ``job.write(..., angles=)``). *mask* weights each section's pixels in the fit (a
    ``SectionMask`` or a fixed image grid array, bool or 0..1; a dict ``{section id: mask}`` gives
    each section its own); None weights every pixel alike. *match_sd*, *background_sd*,
    *artifact_sd*, *background_mean* and *artifact_mean* set emlddmm's pixel classes (``sigmaM``,
    ``sigmaB``, ``sigmaA``, ``muB``, ``muA``; None is its own). One fit over the whole stack, in the
    engine service; a section left out of the stack is in ``.failed``.
    """
    if fit not in FITS:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"fit is one of {', '.join(FITS)}; got {fit!r}"
        )
    if plane not in ("held", "free"):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"plane is 'held' or 'free'; got {plane!r}")
    free = plane == "free"
    if free and fit != "both":
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "plane 'free' fits the plane, each section's motion and the warp together: "
            "fit is 'both'",
        )
    steps = check_iterations(iterations)
    held = sections_of(sections)
    ctx = held[0].context()
    given = (match_sd, background_sd, artifact_sd, background_mean, artifact_mean)
    sorting = {name: value for name, value in zip(SORTING_NAMES, given, strict=True)}
    ask = Ask(
        list(dict.fromkeys(section.id for section in held)),
        float(slot_um),
        section_image,
        atlas_image,
        need_transform=True,
        extra_images=blocks.extra_tuple(section_image, list(extra_images)),
        masks={
            section.id: weights
            for section in held
            if (weights := section_mask(mask_for(mask, section), section)[1]) is not None
        },
    )
    stack = build_stack(ctx, ask)
    rigid, warp = fit in ("transform", "both"), fit in ("warp", "both")
    method = stack_method(
        stack,
        steps,
        kernel_um=float(kernel_um),
        warp_freedom=float(warp_freedom),
        rigid=rigid,
        warp=warp,
        atlas_extent_um=_atlas_extent_um(ctx),
        sorting=sorting,
        free_plane=free,
        out_of_plane=bool(out_of_plane),
    )
    result, centre = _register(ctx, stack, method)
    lattices = [lattice_of(placed) for placed in stack.sections]
    whole = result.transform if warp else _linear(result)
    warped = [
        _atlas_um(whole, placed.slot * stack.spacing_um, lattice.points) + centre
        for placed, lattice in zip(stack.sections, lattices, strict=True)
    ]
    settings = {
        "section_image": section_image,
        **({"extra_images": list(ask.extra_images)} if ask.extra_images else {}),
        "atlas_image": atlas_image,
        "kernel_um": float(kernel_um),
        "fit": fit,
        **({"plane": "free"} if free else {}),
        "slot_um": ask.slot_um,
        "warp_freedom": float(warp_freedom),
        "iterations": int(iterations),
        "sorting": {name: value for name, value in sorting.items() if value is not None},
        **({"out_of_plane": True} if out_of_plane else {}),
    }
    chosen = _chosen(stack, method)
    if free:
        made, failed = _free_plane_proposals(
            ctx, stack, result, centre, lattices, warped, settings, chosen
        )
        return _proposals(made, failed)
    record = result.parameters["StackLDDMMRegistration"]
    note = f"emlddmm stack fit, atlas {stack.resolved}, {len(stack.sections)} sections"
    made: list[Proposal] = []
    for placed, lattice, points in zip(stack.sections, lattices, warped, strict=True):
        section = placed.section
        native, off_plane = section.native_from_atlas(points, lattice.shape)
        if fit == "transform" and not section.view.deformation:
            gxy = np.concatenate(
                [lattice.pixels.reshape(-1, 2), np.ones((len(lattice.points), 1))], 1
            )
            matrix = np.linalg.lstsq(gxy, native.reshape(-1, 2), rcond=None)[0].T
            made.append(
                section.view.transform_from(
                    matrix,
                    note=note,
                    images=(section_image, *ask.extra_images),
                    digest=section.digest,
                )
            )
            continue
        weights = (
            weights_on_grid(stack, placed, np.asarray(record["matching_weights"])[placed.slot])
            if warp
            else None
        )
        made.append(
            section.view.deformation_from(
                expand(native, *section.size),
                digest=section.digest,
                note=note,
                meta={
                    "inputs": section.inputs,
                    "estimated": blocks.estimated_block(weights, section.outline),
                    "off_plane_um": {"max": round(float(np.abs(off_plane).max()), 1)},
                },
                weights=weights,
                settings=settings,
                engine_settings=chosen,
                engine_version=VERSION,
                initial_transform="current" if section.applied is not None else "linear",
            )
        )
    return _proposals(made, stack.refused)


@plain_numbers
def emlddmm_plane(
    sections: Any,
    slot_um: float,
    *,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    iterations: int = 100,
) -> Proposals:
    """emlddmm's own stack fit with the plane free and no warp, from the *sections*' written
    placements, as position proposals not written: the stack's cutting angles and each section's
    position on them. Each proposal holds at the plane found (``proposal.at_position_mm``, and the
    stack's pair as ``proposal.at_angles``; ``proposal.picture()`` draws the section there);
    ``job.write(proposals, angles=proposals[0].at_angles)`` keeps it. *slot_um* is as for
    :func:`emlddmm`. A gradient descent that ends where it began measured nothing: fits from
    angles either side that end together are the answer. One fit over the whole stack, in the
    engine service; a section left out of the stack is in ``.failed``.
    """
    steps = check_iterations(iterations)
    held = sections_of(sections)
    ctx = held[0].context()
    ask = Ask(
        list(dict.fromkeys(section.id for section in held)),
        float(slot_um),
        section_image,
        atlas_image,
        need_transform=False,
    )
    stack = build_stack(ctx, ask)
    method = stack_method(
        stack,
        steps,
        kernel_um=EXAMPLE.kernel_um,
        warp_freedom=EXAMPLE.warp_freedom,
        rigid=True,
        warp=False,
        atlas_extent_um=_atlas_extent_um(ctx),
        sorting=dict.fromkeys(SORTING_NAMES),
        free_plane=True,
        out_of_plane=False,
    )
    result, centre = _register(ctx, stack, method)
    angles, positions = _found_plane(ctx, stack, result, centre)
    made = [
        placed.section.view.placed_at(position).at(position_mm=position, angles=angles)
        for placed, position in zip(stack.sections, positions, strict=True)
    ]
    return _proposals(made, stack.refused)


def stack_method(
    stack: Stack,
    steps: list[int],
    *,
    kernel_um: float,
    warp_freedom: float,
    rigid: bool,
    warp: bool,
    atlas_extent_um: tuple[float, float, float],
    sorting: Mapping[str, float | None],
    free_plane: bool,
    out_of_plane: bool,
) -> StackLDDMMRegistration:
    """The registration a call runs: emlddmm's published mouse serial-section example, each
    section weighed as the gap it stands for (the warp's spread times sqrt(k), the warp's and the
    affine's steps times k, k the section's thickness over the slot spacing), the affine step scaled
    to the atlas's size and the slice step to the example's slice spacing; no rigid fit holds the
    affine and the motions, no warp starts the velocity past every step. The sorting's None
    values are the method's own spreads, the background 1 on a white slide (else 0) and the
    artifact 0 on a white slide (else the stack's quantile), the further channels 0.
    """
    k = stack.weight_um / stack.spacing_um
    channels = int(np.shape(stack.images)[0])
    blank = (0.0,) * (channels - 1)
    background = (float(stack.white_slide), *blank)
    artifact = (0.0, *blank) if stack.white_slide else None
    defaults = StackLDDMMRegistration()
    match_sd, background_sd, artifact_sd, background_mean, artifact_mean = (
        sorting[name] for name in SORTING_NAMES
    )
    up = -np.asarray(stack.dy, np.float64)
    return StackLDDMMRegistration(
        kernel_um=float(kernel_um),
        velocity_spacing_um=EXAMPLE.velocity_size_um,
        regularizer_sd=float(warp_freedom) * math.sqrt(k),
        iterations=tuple(int(n) for n in steps),
        learning_rate=EXAMPLE.warp_step * k,
        warp_start=0 if warp else EXAMPLE.no_warp,
        affine_learning_rate=(
            EXAMPLE.affine_step * k * atlas_step_scale(atlas_extent_um) if rigid else 0.0
        ),
        slice_learning_rate=(
            EXAMPLE.slice_step * EXAMPLE.slice_um / stack.spacing_um if rigid else 0.0
        ),
        matching_sd=defaults.matching_sd if match_sd is None else match_sd,
        background_sd=defaults.background_sd if background_sd is None else background_sd,
        artifact_sd=defaults.artifact_sd if artifact_sd is None else artifact_sd,
        background_mean=background if background_mean is None else background_mean,
        artifact_mean=artifact if artifact_mean is None else artifact_mean,
        lock_slice_axis=not free_plane,
        out_of_plane=out_of_plane,
        up_vector=(float(up[0]), float(up[1]), float(up[2])) if free_plane else None,
        device=OPTIONS.device,
        dtype=OPTIONS.dtype,
    )


def registered(
    method: StackLDDMMRegistration, fixed: Image, moving: Image, start: Transform, mask: np.ndarray
) -> RegistrationResult:
    """``method.register`` as the engine service runs it, the GPU's cache emptied after."""
    try:
        return method.register(fixed, moving, initial_transform=start, fixed_mask=mask)
    finally:
        if on_gpu(resolve_device(method.device)):
            import torch

            torch.cuda.empty_cache()


def _register(
    ctx: ToolContext, stack: Stack, method: StackLDDMMRegistration
) -> tuple[RegistrationResult, np.ndarray]:
    """Fit the job's atlas image (averaged to 50 um here, over its mean, about its centre) to the
    stack from where the sections stand, in the engine service; the result and the atlas centre
    (atlas um) its moving points are about."""
    atlas = averaged_image(ctx.atlas.brainglobe, stack.resolved)
    values = atlas.image.astype(np.float64)
    values /= max(float(np.mean(np.abs(values))), 1e-12)
    centre = np.asarray(atlas.centre, np.float64)
    moving = volume(
        values,
        [np.asarray(axis, np.float64) - c for axis, c in zip(atlas.axes, centre, strict=True)],
    )
    rotation = np.asarray(stack.rotation, np.float64)
    start = np.eye(4)
    start[:3, :3] = rotation
    start[:3, 3] = -rotation @ (np.asarray(stack.origin_um, np.float64) - centre)
    try:
        result = executor.run(
            registered,
            method,
            stack.fixed_image(),
            moving,
            AffineTransform(np.linalg.inv(start)),
            np.asarray(stack.weights, np.float64),
            cost=executor.Cost(cpu=0),
        )
    except ENGINE_FAILURES as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise RefusedError(RefusalCode.FIT_FAILED, f"emlddmm failed: {failure}") from exc
    return result, centre


def _linear(result: RegistrationResult) -> Transform:
    """The fit's affine and slice motions without its warp: stack points to centred atlas um."""
    record = result.parameters["StackLDDMMRegistration"]
    affine = np.asarray(record["affine"], np.float64)
    turns = np.asarray(record["slice_affines"], np.float64)
    return AffineTransform(np.linalg.inv(affine)) @ SliceAffineTransform(
        np.asarray(record["slice_depths_um"], np.float64), np.linalg.inv(turns)
    )


def _atlas_um(transform: Transform, depth_um: float, points: np.ndarray) -> np.ndarray:
    """``(n, 3)``: stack ``(row, col)`` um on the plane at *depth_um* carried by *transform*."""
    lifted = np.concatenate([np.full((len(points), 1), depth_um), points], axis=1)
    return transform.transform_points(lifted) if len(points) else np.zeros((0, 3))


def _found_plane(
    ctx: ToolContext, stack: Stack, result: RegistrationResult, centre: np.ndarray
) -> tuple[tuple[float, float], list[float]]:
    """The stack's cutting angles ``(pitch_deg, yaw_deg)`` read from the fit's 3-D affine, and
    each section's position on them, mm, at the slot it was fitted in."""
    affine = np.asarray(result.parameters["StackLDDMMRegistration"]["affine"], np.float64)
    inverse = np.linalg.inv(affine)
    found = [
        ctx.atlas.placement_of(
            affine[0, :3].tolist(),
            (
                (inverse @ np.array([placed.slot * stack.spacing_um, 0.0, 0.0, 1.0]))[:3] + centre
            ).tolist(),
        )
        for placed in stack.sections
    ]
    angles = (float(found[0]["pitch_deg"]), float(found[0]["yaw_deg"]))
    return angles, [float(plane["position_mm"]) for plane in found]


def _free_plane_proposals(
    ctx: ToolContext,
    stack: Stack,
    result: RegistrationResult,
    centre: np.ndarray,
    lattices: list[Lattice],
    warped: list[np.ndarray],
    settings: dict[str, Any],
    chosen: dict[str, Any],
) -> tuple[list[Proposal], list[tuple[str, RefusedError]]]:
    """Each section's map read on its plane at the stack's found angles, a deformation held there
    that moves the section to that plane's position when written, how far the map lies off that
    plane with it; each section it could not be read for, with its refusal."""
    angles, positions = _found_plane(ctx, stack, result, centre)
    made: list[Proposal] = []
    failed = list(stack.refused)
    for placed, lattice, position, points in zip(
        stack.sections, lattices, positions, warped, strict=True
    ):
        section = placed.section
        try:
            native, off = ctx.atlas.planes(
                position, pitch_deg=angles[0], yaw_deg=angles[1]
            ).onto_plane(points)
            made.append(
                section.view.deformation_from(
                    expand(native.reshape(*lattice.shape, 2), *section.size),
                    position_mm=position,
                    angles=angles,
                    digest=section.digest,
                    note=f"emlddmm stack fit, plane free, atlas {stack.resolved}",
                    meta={
                        "inputs": section.inputs,
                        "off_plane_um": {"max": round(float(np.abs(off).max()), 1)},
                    },
                    settings=settings,
                    engine_settings=chosen,
                    engine_version=VERSION,
                )
            )
        except ValueError as exc:
            failed.append((placed.id, RefusedError(RefusalCode.FIT_FAILED, f"{placed.id}: {exc}")))
        except RefusedError as refusal:
            failed.append((placed.id, refusal))
    return made, failed


def _proposals(made: list[Proposal], failed: list[tuple[str, RefusedError]]) -> Proposals:
    """The proposals made and each section that gave none with its refusal."""
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )


def _atlas_extent_um(ctx: ToolContext) -> tuple[float, float, float]:
    """The job's atlas volume's extent, um per axis."""
    atlas = ctx.atlas
    extent = [float(n) * float(r) for n, r in zip(atlas.shape, atlas.resolution_um, strict=True)]
    return extent[0], extent[1], extent[2]


def _chosen(stack: Stack, method: StackLDDMMRegistration) -> dict[str, Any]:
    """What the call picked from the stack and the registration it ran, kept with each
    deformation."""
    return {
        "slot_um": stack.slot_um,
        "slot_spacing_along_normal_um": round(stack.spacing_um, 3),
        "n_slots": stack.n_slots,
        "stack_shape": list(stack.images.shape),
        "largest_plane_tilt_deg": round(stack.tilt_deg, 3),
        "section_px_um": stack.section_um,
        "section_stands_for_um": round(stack.weight_um, 2),
        "device": resolve_device(OPTIONS.device),
        "memory_estimate_gb": round(stack.memory_gb, 2),
        "memory_limit_gb": OPTIONS.memory_limit_gb,
        "StackLDDMMRegistration": asdict(method),
    }
