"""STalign's 3-D-to-slice fit as a script calls it: ``langslice.engines.stalign_3d``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationInputs, moving_scale
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import blocks
from langslice.engines.atlas_average import averaged_image
from langslice.engines.channels import named
from langslice.engines.lddmm.engine import VERSION, LDDMMRegistration
from langslice.engines.pixels import atlas_footprint
from langslice.engines.stain import AreaAverage, SlideTissueLevels
from langslice.engines.stalign_fit.mixture import StalignMixture
from langslice.job.context import ToolContext
from langslice.job.given_images import fixed_on_grid, picked
from langslice.job.registration import Registration, digest_now
from langslice.job.section import Section


@dataclass(frozen=True)
class SliceSettings:
    """STalign's settings of its 3-D-to-slice fit as ``stalign_3d`` runs it: the three classes'
    spreads (``sigmaM``, ``sigmaB``, ``sigmaA``), the artifact and background brightnesses (``muA``,
    ``muB``), the time steps and how far the velocity grid reaches past the atlas (``expand``).
    """

    spread: float = 2.0
    artifact_mean: float = 3.0
    background_mean: float = 0.0
    time_steps: int = 4
    expand: float = 1.25


SLICE = SliceSettings()


def target_to_atlas(section: Section, um: float) -> np.ndarray:
    """4 x 4: target (z, row um, col um) -> atlas um, through the section's placement and plane."""
    to_um = blocks.planes_of(section).pixel_to_um()
    from_grid = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
    m = to_um @ from_grid
    d_row, d_col = m[:, 1] / um, m[:, 0] / um
    n = np.cross(d_col, d_row)
    n /= np.linalg.norm(n)
    basis = np.eye(4)
    basis[:3, 0], basis[:3, 1], basis[:3, 2], basis[:3, 3] = n, d_row, d_col, m[:, 2]
    return basis


def volume_image(source: Any, image: Any) -> Image:
    """The image *image* of the atlas object *source* (the job's) at 50 um as STalign's 3-D fit
    reads it: over its mean absolute value, then its squared deviation as a second channel.
    """
    averaged = averaged_image(source, image)
    values = averaged.image / np.mean(np.abs(averaged.image))
    stacked = np.stack([values, (values - values.mean()) ** 2], -1)
    affine = np.zeros((4, 4))
    for axis in range(3):
        held = averaged.axes[axis]
        affine[axis, 2 - axis] = held[1] - held[0]
        affine[axis, 3] = held[0]
    affine[3, 3] = 1.0
    return Image(stacked, affine)


def target(
    section: Section, section_image: Any, *, damage: bool = True
) -> tuple[Image, float, np.ndarray | None]:
    """The section image as STalign's 3-D fit reads it (:class:`SlideTissueLevels`, then
    :class:`AreaAverage` to 10 um) in micrometres of the atlas at the section's placement, the
    micrometres of one fixed image grid pixel, and with *damage* the weights on that image's grid
    that leave out the marked damage and its margin where the placement lays them (None while
    nothing is marked)."""
    from langslice.job.masks import SectionMask, damage_zone

    labels = blocks.atlas_of(section).reslice(section.slice_plane, "annotation")
    zone = damage_zone(section) if damage else None
    inputs = RegistrationInputs(
        fixed=fixed_on_grid(picked(section_image, section, section.slice_plane), section),
        moving=labels,
        initial_transform=section.transform(),
        fixed_mask=None
        if zone is None
        else (~SectionMask.from_array(section, zone, grid="native")).weights,
        labels=labels,
    )
    scale = moving_scale(inputs.initial_transform or AffineTransform.identity(2), inputs.fixed)
    for step in (SlideTissueLevels(), AreaAverage(moving_spacing_um=None)):
        inputs = step(inputs)
    fixed = inputs.fixed
    kept = None if inputs.fixed_mask is None else np.asarray(inputs.fixed_mask, np.float32)
    return (
        Image(fixed.array, np.diag([scale, scale, 1.0]) @ fixed.affine),
        scale * section.spacing_mm,
        kept,
    )


def fitted_points(
    call: _SliceCall,
    fixed: Image,
    size: tuple[int, int],
    um: float,
    start: np.ndarray,
    atlas: Image,
    kept: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], str]:
    """Every fixed image grid pixel's atlas point (atlas um) under the 3-D-to-slice fit from
    *start* (comparing the pixels *kept* weighs, every one without it), the fit's record and its
    device.
    """
    weighting = StalignMixture(
        "classic",
        spreads=(SLICE.spread, SLICE.spread, SLICE.spread),
        background_mean=SLICE.background_mean,
        artifact_mean=SLICE.artifact_mean,
    )
    method = LDDMMRegistration(
        kernel_um=call.kernel_um,
        displacement_um=call.displacement_um,
        time_steps=SLICE.time_steps,
        iterations=call.iterations,
        matching_sd=SLICE.spread,
        expand=SLICE.expand,
        mixture=weighting,
        starting_weight=weighting.starting_weight,
        refit_affine=True,
        affine_step_control=True,
        device=call.device,
    )
    result = method.register(
        fixed, atlas, initial_transform=AffineTransform(start[:, [2, 1, 3]]), fixed_mask=kept
    )
    width, height = size
    rows, cols = np.indices((height, width), dtype=np.float64)
    query = np.stack([cols.ravel() * um, rows.ravel() * um], -1)
    record = dict(result.parameters["LDDMMRegistration"])
    return result.transform.transform_points(query), record, str(record["device"])


@dataclass(frozen=True)
class _SliceCall:
    """Hold what every section of one 3-D-to-slice call shares."""

    ctx: ToolContext
    device: str
    section_image: Any
    atlas_image: Any
    kernel_um: float
    displacement_um: float
    iterations: int
    damage: bool = True
    volumes: dict[str, Image] = field(default_factory=dict[str, Image])

    def volume(self, resolved: str) -> Image:
        """The atlas image *resolved* (or the call's own volume) as a volume, read once per
        call."""
        if resolved not in self.volumes:
            given = self.atlas_image if not isinstance(self.atlas_image, str) else resolved
            self.volumes[resolved] = volume_image(self.ctx.atlas.held, given)
        return self.volumes[resolved]

    @property
    def settings(self) -> dict[str, Any]:
        """The call's settings, as the deformation records them."""
        return {
            "section_image": named(self.section_image),
            "atlas_image": named(self.atlas_image),
            "kernel_um": self.kernel_um,
            "displacement_um": self.displacement_um,
            "iterations": self.iterations,
            "fit": "3d_to_slice",
            "device": self.device,
            "damage": self.damage,
        }


def _own_angles(ctx: ToolContext, points: np.ndarray, centre: np.ndarray) -> list[float] | None:
    """The cutting angles of the plane that fits *points* best; None past the tilt limit."""
    _values, vectors = np.linalg.eigh(np.cov((points - centre).T))
    try:
        own = ctx.atlas.placement_of(vectors[:, 0].tolist(), centre.tolist())
    except RefusedError:
        return None
    return [round(float(own["pitch_deg"]), 3), round(float(own["yaw_deg"]), 3)]


def _fit(call: _SliceCall, name: str) -> Registration | RefusedError:
    """Fit one section and read its map on the plane at the stack's angles."""
    ctx = call.ctx
    try:
        section = ctx.section(name)
        sid = section.id
        if section.affine is None:
            raise RefusedError(RefusalCode.PRECONDITION, f"{sid} needs a transform first")
        digest = digest_now(section.reach, section.reach.records.get(sid))
        resolved = blocks.atlas_name(section, call.atlas_image)
        try:
            fixed, um, kept = target(section, call.section_image, damage=call.damage)
        except ValueError as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"STalign cannot read {sid}: {exc}; the section keeps its placement.",
            ) from exc
        gw, gh = section.fixed_size
        try:
            found, record, device = fitted_points(
                call,
                fixed,
                (gw, gh),
                um,
                target_to_atlas(section, um),
                call.volume(resolved),
                kept,
            )
        except ENGINE_FAILURES as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED, f"STalign failed: {type(exc).__name__}: {exc}"
            ) from exc
        points = found.reshape(gh, gw, 3)
        tissue = atlas_footprint(
            blocks.moving_image(section, "annotation").array,
            blocks.moving_to_fixed(section),
            (gw, gh),
        )
        inside = points[tissue] if tissue.any() else points.reshape(-1, 3)
        centre = inside.mean(axis=0)
        pitch, yaw = (float(value) for value in section.angles)
        to_um = blocks.planes_of(section).pixel_to_um().reshape(-1, 3, 3)[0]
        stack_normal = np.cross(to_um[:, 0], to_um[:, 1])
        placed = ctx.atlas.placement_of(stack_normal.tolist(), centre.tolist())
        position = float(placed["position_mm"])
        try:
            native, off = ctx.atlas.planes(position, pitch_deg=pitch, yaw_deg=yaw).onto_plane(
                points
            )
        except ValueError as exc:
            raise RefusedError(
                RefusalCode.FIT_FAILED,
                f"STalign carried {sid} to a plane outside the atlas ({exc}); "
                "the section keeps its placement.",
            ) from exc
        off_inside = np.abs(off[tissue] if tissue.any() else off)
        return section.deformation_from(
            native,
            position_mm=position,
            angles=(pitch, yaw),
            digest=digest,
            note=f"STalign 3-D to slice, atlas {resolved}",
            meta={
                "off_plane_um": {
                    "median": round(float(np.median(off_inside)), 1),
                    "max": round(float(off_inside.max()), 1),
                },
                "own_angles": _own_angles(ctx, inside, centre),
            },
            settings=call.settings,
            engine_settings={
                "sigmaR": record["regularizer_sd"],
                "epV": record["learning_rate"],
                "epL": record["affine_learning_rate"][0],
                "epT": record["affine_learning_rate"][1],
                "niter": record["iterations"],
                "method": "LDDMMRegistration",
                "device": device,
            },
            engine_version=VERSION,
        )
    except RefusedError as refusal:
        return refusal


def slice_registrations(
    ctx: ToolContext,
    device: str,
    sections: list[str],
    *,
    section_image: Any,
    atlas_image: Any,
    kernel_um: float,
    displacement_um: float,
    iterations: int,
    damage: bool = True,
) -> tuple[list[Registration], list[tuple[str, RefusedError]]]:
    """Each section's 3-D-to-slice fit as a registration at its plane, or its refusal."""
    if not sections:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "name at least one section")
    if int(iterations) < 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"iterations is 0 or more; got {iterations}")
    made: list[Registration] = []
    failed: list[tuple[str, RefusedError]] = []
    call = _SliceCall(
        ctx,
        device,
        section_image,
        atlas_image,
        float(kernel_um),
        float(displacement_um),
        int(iterations),
        bool(damage),
    )
    for name in sections:
        found = _fit(call, name)
        if isinstance(found, RefusedError):
            failed.append((name, found))
        else:
            made.append(found)
    return made, failed


__all__ = ["slice_registrations"]
