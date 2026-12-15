"""LDDMM as a registration method: :class:`LDDMMRegistration`.

Large deformation diffeomorphic metric mapping (Beg et al. 2005), as STalign
2.0 runs it in 2-D (Clifton et al. 2023), built on ``stackfit``'s pieces: the
transform is a :class:`~langslice.engines.stackfit.velocity.VelocityField`
(smooth velocities flowed in a few steps, so it bends without folding), the
moving image is matched to the fixed one in the fixed image's intensities
(:func:`~langslice.engines.stackfit.losses.intensity_matched`, a gain and an
offset per channel) and compared by mean squares
(:func:`~langslice.engines.stackfit.losses.mean_squares`), and the
regularizer charges the velocity's ``(1 - a^2 Laplacian)^p`` norm. The
energy is STalign's,

``E = sum_x W (f(I(phi(x))) - J(x))^2 / (2 sigmaM^2)
+ DV / (2 sigmaR^2) sum_t |L v_t|^2``,

and the fit is STalign's gradient descent: the parameters are the whitened
velocity, so a plain step on them is the kernel-smoothed step on the
velocity.

The velocity lives in the moving image's frame, as STalign's does: a fixed
point is carried by the initial transform into the moving image's plane, in
micrometres along its rows and columns (the frame), the flow moves it there,
and the moving image is read at the result. The result is a
:class:`~langslice.engines.stackfit.velocity.VelocityTransform` of the fixed
space (the frame, the flow, the frame back), the initial transform after it.
An initial transform that is not affine (a deformation the section holds)
reads the moving image onto the fixed grid through it first, and the
velocity lives on the fixed grid in micrometres at the initial transform's
scale.

With *refit_affine* the affine that carries the fixed image's points into
the moving image is fitted with the velocity, a plain gradient step on its
linear part and on its shift (STalign's ``epL`` and ``epT``, chosen from
the images as STalign chooses them unless given; taken ten times smaller
while the velocity moves, as STalign takes them), and the result is that
affine's inverse after the velocity's transform. Landmark pairs
(*fixed_points*, *moving_points*) add STalign's point term
``sum |A phi^-1(p) - q|^2 / (2 sigmaP^2)``: each moving point flowed
forward (the velocity's exact inverse) and taken by the affine into the
fixed space, near its fixed point. Both need an affine initial transform.

The matching weights ``W`` are 1 (a fixed mask's where one is given) unless
a *mixture* weighs each pixel as matching, background or artifact
(:func:`~langslice.engines.stackfit.mixture.mixture_weights`, STalign's and
emlddmm's EM step, or a callable of the same arguments), every
*mixture_every* steps from step *mixture_start*.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    Metric,
    RegistrationResult,
    channels,
    collapsed,
    resampled,
)
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.engines._lddmm.steps import (
    STEPS,
    Landmarks,
    SourceGrid,
    affine_steps,
    intensity_scale,
    regularizer_sd,
    smoothing_kernel,
    stable_step,
)
from langslice.engines._shared.devices import on_gpu, resolve_device
from langslice.runtime.slots import gpu_turn

MixtureCall = Callable[..., Any]
"""``mixture(residual, fixed, observed)`` of torch tensors ``(1, C, H, W)``
(``observed`` ``(1, 1, H, W)``) returning a
:class:`~langslice.engines.stackfit.mixture.MixtureWeights`."""

VERSION = "LangSlice LDDMM (STalign 2.0 energy and steps)"


@dataclass(frozen=True)
class _Frame:
    """Where a fit samples: the source image ``(K, h, w)`` with its origin and
    pixel step in the field's micrometres (x, y), and the affine *to_field*
    from fixed points to those micrometres; when the initial transform is
    affine, *start* (it) and *from_moving* (moving points to the field's
    micrometres)."""

    source: np.ndarray
    origin_um: tuple[float, float]
    spacing_um: tuple[float, float]
    to_field: AffineTransform
    start: AffineTransform | None = None
    from_moving: AffineTransform | None = None


@dataclass(frozen=True)
class LDDMMRegistration:
    """LDDMM of a 2-D moving image to a 2-D fixed one (module text).

    Parameters
    ----------
    kernel_um
        The width ``a`` of the kernel that smooths the velocity, um: the
        scale below which the transform does not bend.
    displacement_um
        The expected displacement, um: the regularizer's weight is chosen so
        the prior allows displacements of about this size (STalign's
        ``sigma_disp``), whatever the pixel size and intensities.
    time_steps
        The velocity fields flowed through, one after another (``nt``).
    iterations
        Gradient steps.
    matching_sd
        The matching term's standard deviation (``sigmaM``), in the fixed
        image's intensity.
    learning_rate
        The velocity's gradient step (``epV``); None takes STalign's: the
        step scaled to the matching term's curvature, lowered to what keeps
        the descent stable.
    regularizer_sd
        The regularizer's standard deviation (``sigmaR``) when given; None
        takes it from *displacement_um*.
    power
        The regularizer's power ``p`` of ``(1 - a^2 Laplacian)``.
    expand
        How far the velocity grid reaches: the moving image's box grown by
        this factor about its centre; its nodes are half a kernel apart.
    contrast_order
        The order of the polynomial that maps the moving image into the
        fixed image's intensities (1: a gain and an offset).
    contrast_ridge
        The ridge added to that least-squares fit; its coefficients are held
        through each step's gradient, as STalign holds them.
    mixture
        The pixel weighting (module text); None weighs every pixel alike.
    mixture_start, mixture_every
        The first step after which the mixture weighs the pixels, and the
        steps between weighings.
    starting_weight
        The matching weight before the mixture's first weighing.
    refit_affine
        Whether the affine initial transform is fitted with the velocity
        (module text).
    affine_learning_rate
        The steps on the affine's linear part and on its shift (``epL``,
        ``epT``); None takes STalign's, chosen from the images.
    fixed_points, moving_points
        Landmark pairs, ``(n, 2)`` physical points of the fixed and the
        moving image, the same pair on each row; None without landmarks.
    landmark_sd_um
        How far a landmark pair may stay apart (``sigmaP``), in the fixed
        image's units.
    device
        ``auto`` (the GPU when torch sees one), ``cpu``, ``cuda`` or a
        numbered GPU; float32 on a GPU, float64 on the CPU.
    """

    kernel_um: float = 500.0
    displacement_um: float = 94.03
    time_steps: int = 4
    iterations: int = 2000
    matching_sd: float = 1.0
    learning_rate: float | None = None
    regularizer_sd: float | None = None
    power: float = 2.0
    expand: float = 2.0
    contrast_order: int = 1
    contrast_ridge: float = 0.1
    mixture: MixtureCall | None = field(default=None, hash=False)
    mixture_start: int = 50
    mixture_every: int = 5
    starting_weight: float = 1.0
    refit_affine: bool = False
    affine_learning_rate: tuple[float, float] | None = None
    fixed_points: np.ndarray | None = field(default=None, hash=False)
    moving_points: np.ndarray | None = field(default=None, hash=False)
    landmark_sd_um: float = 20.0
    device: str = "auto"

    parallel_fits = 1

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Transform | None = None,
        fixed_mask: Image | np.ndarray | None = None,
        moving_mask: Image | np.ndarray | None = None,
        metric: Metric | Sequence[Metric | None] | None = None,
        regularizer: Callable[[Any], Any] | None = None,
        weights: Sequence[float] | None = None,
    ) -> RegistrationResult:
        """Register *moving* to *fixed*
        (:class:`~langslice.core.geometry.registration.RegistrationMethod`).

        *fixed* is 2-D on an axis-aligned grid, one channel or several;
        *moving* any 2-D image with any number of channels, all of them
        mapped into each fixed channel's intensity. *metric* is None or
        ``mean_squares`` (one for every channel), or a callable
        ``metric(moving, fixed, weight)`` of torch tensors ``(1, C, H, W)``
        (``weight`` ``(1, 1, H, W)``) returning a ``(1,)`` loss in place of
        mean squares. *regularizer* is a callable of the
        :class:`~langslice.engines.stackfit.velocity.VelocityField` whose loss
        is added each step. *weights* weigh the fixed channels (each 1).
        *fixed_mask* (an array on the fixed grid or an ``Image`` in fixed
        space) and *moving_mask* (an array on the moving grid or an ``Image``
        in moving space, read where each fixed pixel lands) leave pixels out
        of the matching term."""
        if metric is not None and metric != "mean_squares" and not callable(metric):
            raise ValueError("an LDDMM metric is mean_squares or a callable")
        if regularizer is not None and not callable(regularizer):
            raise ValueError("an LDDMM regularizer is a callable of the velocity field")
        started = time.perf_counter()
        linear = fixed.affine[:2, :2]
        if fixed.dimension != 2 or fixed.physical_dimension != 2 or linear[0, 1] or linear[1, 0]:
            raise ValueError("the fixed image is 2-D on an axis-aligned grid")
        initial = AffineTransform.identity(2) if initial_transform is None else initial_transform
        values = channels(fixed).transpose(2, 0, 1).astype(np.float64)
        count = values.shape[0]
        channel_weights = np.ones(count) if weights is None else np.asarray(weights, np.float64)
        if channel_weights.shape != (count,):
            raise ValueError(f"weights has {channel_weights.size} entries for {count} channels")
        frame = _frame(fixed, moving, initial)
        landmarks = self.fixed_points is not None or self.moving_points is not None
        if (self.refit_affine or landmarks) and frame.start is None:
            raise ValueError("refit_affine and landmarks need a 2-D moving image and an affine")
        if landmarks and (
            self.fixed_points is None
            or self.moving_points is None
            or np.shape(self.fixed_points) != np.shape(self.moving_points)
            or np.shape(self.fixed_points)[-1:] != (2,)
        ):
            raise ValueError("fixed_points and moving_points are (n, 2) arrays of the same pairs")
        fixed_weight = _fixed_weight(fixed_mask, fixed)
        moving_weight = _moving_weight(moving_mask, moving, initial, fixed, frame)
        velocity, fitted, record = _fit(
            self,
            values,
            frame,
            fixed,
            fixed_weight=fixed_weight,
            moving_weight=moving_weight,
            channel_weights=channel_weights,
            metric=metric if callable(metric) else None,
            regularizer=regularizer,
        )
        if fitted is not None:
            initial = fitted
            assert frame.from_moving is not None
            to_field = frame.from_moving @ fitted
            assert isinstance(to_field, AffineTransform)
        else:
            to_field = frame.to_field
        step = velocity.transform(frame=to_field)
        record["runtime_s"] = round(time.perf_counter() - started, 2)
        return RegistrationResult(
            transform=initial @ step,
            method=type(self).__name__,
            version=f"{VERSION}; {record['device']}",
            runtime_s=time.perf_counter() - started,
            parameters={"LDDMMRegistration": record},
        )


def _frame(fixed: Image, moving: Image, initial: Transform) -> _Frame:
    """The source a fit samples and the frame of its velocity (module text)."""
    affine = collapsed(initial)
    if affine is not None and moving.dimension == 2:
        reads = moving.physical_dimension
        columns = moving.affine[:reads, :2]
        spacing = (float(np.linalg.norm(columns[:, 0])), float(np.linalg.norm(columns[:, 1])))
        to_index = AffineTransform(moving.affine).inverse()
        from_moving = AffineTransform(np.diag([spacing[0], spacing[1], 1.0])) @ to_index
        held = from_moving @ affine
        assert isinstance(held, AffineTransform) and isinstance(from_moving, AffineTransform)
        return _Frame(
            source=channels(moving).transpose(2, 0, 1).astype(np.float64),
            origin_um=(0.0, 0.0),
            spacing_um=spacing,
            to_field=held,
            start=affine,
            from_moving=from_moving,
        )
    on_fixed = np.asarray(resampled(moving, initial, fixed), dtype=np.float64)
    if on_fixed.ndim == 2:
        on_fixed = on_fixed[..., None]
    scale = _scale(initial, fixed)
    origin = fixed.origin
    spacing = np.diag(fixed.affine[:2, :2])
    return _Frame(
        source=on_fixed.transpose(2, 0, 1),
        origin_um=(float(origin[0] * scale), float(origin[1] * scale)),
        spacing_um=(float(spacing[0] * scale), float(spacing[1] * scale)),
        to_field=AffineTransform(np.diag([scale, scale, 1.0])),
    )


def _scale(initial: Transform, fixed: Image) -> float:
    """Moving units per fixed unit at the fixed image's centre: the square
    root of the area a fixed pixel there takes in the moving space."""
    centre = fixed.index_to_physical((np.asarray(fixed.shape[::-1], np.float64) - 1.0) / 2.0)
    step = np.diag(fixed.affine[:2, :2])
    points = np.stack([centre, centre + [step[0], 0.0], centre + [0.0, step[1]]])
    moved = initial.transform_points(points)
    across, down = moved[1] - moved[0], moved[2] - moved[0]
    area = math.sqrt(max(float(across @ across * (down @ down) - (across @ down) ** 2), 0.0))
    return math.sqrt(area / abs(float(step[0] * step[1])))


def _fixed_weight(mask: Image | np.ndarray | None, fixed: Image) -> np.ndarray | None:
    """A fixed mask as weights on the fixed grid; None for every pixel."""
    if mask is None:
        return None
    if isinstance(mask, Image):
        return np.asarray(resampled(mask, AffineTransform.identity(2), fixed), np.float64)
    held = np.asarray(mask, dtype=np.float64)
    if held.shape != fixed.shape:
        raise ValueError(f"fixed_mask is {held.shape}; the fixed image is {fixed.shape}")
    return held


def _moving_weight(
    mask: Image | np.ndarray | None, moving: Image, initial: Transform, fixed: Image, frame: _Frame
) -> np.ndarray | None:
    """A moving mask on the source's grid, read with it; None for every pixel."""
    if mask is None:
        return None
    held = mask if isinstance(mask, Image) else moving.with_array(np.asarray(mask, np.float64))
    if frame.source.shape[1:] == fixed.shape and frame.to_field.matrix[0, 1] == 0.0:
        return np.asarray(resampled(held, initial, fixed), np.float64)
    return np.asarray(resampled(held, AffineTransform.identity(2), moving), np.float64)


def _fit(
    method: LDDMMRegistration,
    values: np.ndarray,
    frame: _Frame,
    fixed: Image,
    *,
    fixed_weight: np.ndarray | None,
    moving_weight: np.ndarray | None,
    channel_weights: np.ndarray,
    metric: Callable[..., Any] | None,
    regularizer: Callable[[Any], Any] | None,
) -> tuple[Any, AffineTransform | None, dict[str, Any]]:
    """The fitted velocity field, the fitted affine (fixed points to moving
    ones) when it was refitted, and the record of how it ran."""
    import torch
    import torch.nn.functional as F

    from langslice.engines.stackfit import losses
    from langslice.engines.stackfit.velocity import VelocityField, inverse_flow

    device = resolve_device(method.device)
    dtype = torch.float32 if on_gpu(device) else torch.float64
    height, width = values.shape[1:]
    pixels = fixed.index_to_physical(fixed.index_grid()).reshape(-1, 2)
    points = frame.to_field.transform_points(pixels)
    determinant = abs(float(np.linalg.det(frame.to_field.matrix[:2, :2])))
    spacing = np.diag(fixed.affine[:2, :2])
    pixel_um = float(math.sqrt(abs(spacing[0] * spacing[1]) * determinant))
    per_axis = (abs(float(spacing[1])), abs(float(spacing[0])))
    nodes = _nodes(frame, method.expand, method.kernel_um)
    sd_r = (
        regularizer_sd(
            method.displacement_um,
            kernel_um=method.kernel_um,
            time_steps=method.time_steps,
            pixel_um=pixel_um,
            matching_sd=method.matching_sd,
            tissue_intensity=intensity_scale(values),
        )
        if method.regularizer_sd is None
        else float(method.regularizer_sd)
    )
    velocity = VelocityField(
        (float(nodes[1][0]), float(nodes[0][0])),
        (float(nodes[1][-1]), float(nodes[0][-1])),
        kernel_um=method.kernel_um,
        spacing_um=method.kernel_um * 0.5,
        steps=method.time_steps,
        power=method.power,
        margin_um=0.0,
        device=device,
        dtype=dtype,
    )
    if tuple(velocity.whitened_velocity.shape[-2:]) != (len(nodes[0]), len(nodes[1])):
        raise RuntimeError("the velocity grid lost a node")
    source_grid = SourceGrid(
        frame.source,
        (frame.origin_um[1], frame.origin_um[0]),
        (frame.spacing_um[1], frame.spacing_um[0]),
    )
    pairs = _pairs(method, frame)
    step = (
        stable_step(
            values,
            source_grid,
            points[:, ::-1],
            pixel_um=per_axis,
            nodes=nodes,
            kernel=smoothing_kernel(nodes, method.kernel_um, method.power),
            matching_sd=method.matching_sd,
            regularizer_sd=sd_r,
            time_steps=method.time_steps,
            landmarks=None if pairs is None else pairs.curvature,
        )
        if method.learning_rate is None
        else float(method.learning_rate)
    )
    affine_rates = (0.0, 0.0)
    if method.refit_affine:
        affine_rates = (
            _affine_rates(method, values, source_grid, points, per_axis, frame)
            if method.affine_learning_rate is None
            else (float(method.affine_learning_rate[0]), float(method.affine_learning_rate[1]))
        )
    cell = float(np.prod(velocity.spacing_um))

    def tensor(array: np.ndarray) -> Any:
        return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)

    fixed_t = tensor(values)[None]
    root = tensor(np.sqrt(channel_weights))[None, :, None, None]
    source = tensor(frame.source)[None]
    observed = tensor(np.ones((height, width)) if fixed_weight is None else fixed_weight)[
        None, None
    ]
    moving_held = None if moving_weight is None else tensor(moving_weight)[None, None]
    points_t = tensor(points)[None]
    pixels_t = tensor(pixels)
    from_moving = None if frame.from_moving is None else tensor(frame.from_moving.matrix)
    moving_to_fixed = (
        None
        if frame.start is None
        else tensor(np.linalg.inv(frame.start.matrix)).requires_grad_(method.refit_affine)
    )
    origin = tensor(np.asarray(frame.origin_um))
    reach = tensor((np.asarray(frame.source.shape[:0:-1]) - 1.0) * np.asarray(frame.spacing_um))
    reach = reach.clamp_min(1e-12)
    pixel_weight = torch.full_like(observed, float(method.starting_weight))
    optimizer = torch.optim.SGD(velocity.parameters(), lr=step)
    energies: list[tuple[float, float]] = []
    with gpu_turn(device) as turn:
        for iteration in range(int(method.iterations)):
            optimizer.zero_grad()
            if method.refit_affine:
                assert moving_to_fixed is not None and from_moving is not None
                into = from_moving @ torch.linalg.inv(moving_to_fixed)
                points_t = (pixels_t @ into[:2, :2].T + into[:2, 2])[None]
            moved = velocity.transform_points(points_t)
            unit = ((moved - origin) / reach * 2.0 - 1.0).reshape(1, height, width, 2)
            read = F.grid_sample(
                source, unit, mode="bilinear", padding_mode="border", align_corners=True
            )
            weight = observed * pixel_weight
            if moving_held is not None:
                landed = F.grid_sample(
                    moving_held, unit, mode="bilinear", padding_mode="border", align_corners=True
                )
                weight = weight * (landed.detach() >= 0.5).to(dtype)
            matched = losses.intensity_matched(
                read,
                fixed_t,
                weight,
                order=method.contrast_order,
                ridge=method.contrast_ridge,
                hold_map=True,
            )
            total = weight.sum()
            if metric is None:
                compared = losses.mean_squares(matched * root, fixed_t * root, weight)
            else:
                compared = metric(matched * root, fixed_t * root, weight)
            matching = compared.sum() * total / (2.0 * method.matching_sd**2)
            smoothness = velocity.whitened_velocity.square().sum() * cell / (2.0 * sd_r**2)
            energy = matching + smoothness
            if pairs is not None:
                assert moving_to_fixed is not None and from_moving is not None
                carried = inverse_flow(
                    tensor(pairs.field_points)[None],
                    velocity.velocity(),
                    velocity.low_um,
                    velocity.high_um,
                )[0]
                back = torch.linalg.inv(from_moving)
                landed = (
                    carried @ (moving_to_fixed @ back)[:2, :2].T + (moving_to_fixed @ back)[:2, 2]
                )
                miss = landed - tensor(pairs.fixed_points)
                energy = energy + miss.square().sum() / (2.0 * method.landmark_sd_um**2)
            if regularizer is not None:
                energy = energy + regularizer(velocity)
            energy.backward()
            optimizer.step()
            if method.refit_affine:
                assert moving_to_fixed is not None and moving_to_fixed.grad is not None
                with torch.no_grad():
                    gradient = moving_to_fixed.grad
                    moving_to_fixed[:2, :2] -= (
                        affine_rates[0] / STEPS.affine_slowdown * gradient[:2, :2]
                    )
                    moving_to_fixed[:2, 2] -= (
                        affine_rates[1] / STEPS.affine_slowdown * gradient[:2, 2]
                    )
                    moving_to_fixed.grad = None
            energies.append((float(matching.detach()), float(smoothness.detach())))
            due = iteration - method.mixture_start
            if method.mixture is not None and due >= 0 and due % method.mixture_every == 0:
                residual = (matched - fixed_t).detach()
                pixel_weight = method.mixture(residual, fixed_t, observed).matching.detach()
    record: dict[str, Any] = {
        "kernel_um": method.kernel_um,
        "displacement_um": method.displacement_um,
        "regularizer_sd": sd_r,
        "learning_rate": step,
        "time_steps": method.time_steps,
        "iterations": int(method.iterations),
        "matching_sd": method.matching_sd,
        "power": method.power,
        "contrast_order": method.contrast_order,
        "contrast_ridge": method.contrast_ridge,
        "velocity_grid": [len(nodes[1]), len(nodes[0])],
        "velocity_spacing_um": method.kernel_um * 0.5,
        "mixture": None if method.mixture is None else _named(method.mixture),
        "metric": "mean_squares" if metric is None else _named(metric),
        "regularizer": None if regularizer is None else _named(regularizer),
        "affine_learning_rate": list(affine_rates) if method.refit_affine else None,
        "landmarks": 0 if pairs is None else len(pairs.fixed_points),
        "energy_first": list(energies[0]) if energies else None,
        "energy_last": list(energies[-1]) if energies else None,
        "device": f"{device} {str(dtype).replace('torch.', '')}",
        "gpu_wait_s": round(turn.waited_s, 1),
    }
    fitted = None
    if method.refit_affine and moving_to_fixed is not None:
        fitted = AffineTransform(np.linalg.inv(moving_to_fixed.detach().double().cpu().numpy()))
    return velocity, fitted, record


@dataclass(frozen=True)
class _Pairs:
    """Landmark pairs as a fit uses them: the moving points in the field's
    micrometres (x, y), the fixed points, and their curvature for the step
    choices (row, column)."""

    field_points: np.ndarray
    fixed_points: np.ndarray
    curvature: Landmarks


def _pairs(method: LDDMMRegistration, frame: _Frame) -> _Pairs | None:
    """The method's landmark pairs in the frame of the fit; None without."""
    if method.fixed_points is None or method.moving_points is None:
        return None
    assert frame.start is not None and frame.from_moving is not None
    field_points = frame.from_moving.transform_points(np.asarray(method.moving_points, float))
    to_fixed = (
        np.linalg.inv(frame.start.matrix)[:2, :2] @ np.linalg.inv(frame.from_moving.matrix)[:2, :2]
    )
    held = to_fixed[::-1, ::-1]
    tensor = held.T @ held / method.landmark_sd_um**2
    return _Pairs(
        field_points=field_points,
        fixed_points=np.asarray(method.fixed_points, float),
        curvature=Landmarks(field_points[:, ::-1], (tensor[0, 0], tensor[0, 1], tensor[1, 1])),
    )


def _affine_rates(
    method: LDDMMRegistration,
    values: np.ndarray,
    source: SourceGrid,
    points: np.ndarray,
    pixel_um: tuple[float, float],
    frame: _Frame,
) -> tuple[float, float]:
    """STalign's steps on the affine (:func:`~langslice.engines._lddmm.steps.affine_steps`)
    in (row, column) order."""
    assert frame.start is not None and frame.from_moving is not None
    swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    to_moving = swap @ np.linalg.inv(frame.from_moving.matrix) @ swap
    linear = (swap @ np.linalg.inv(frame.start.matrix) @ swap)[:2, :2]
    landmarks = None
    if method.moving_points is not None:
        landmarks = np.asarray(method.moving_points, float)[:, ::-1]
    return affine_steps(
        values,
        source,
        points[:, ::-1],
        pixel_um=pixel_um,
        matching_sd=method.matching_sd,
        to_moving=to_moving,
        linear=linear,
        landmarks=landmarks,
        landmark_sd_um=method.landmark_sd_um,
    )


def _nodes(frame: _Frame, expand: float, kernel_um: float) -> list[np.ndarray]:
    """The velocity grid's nodes (rows, columns), micrometres: the source's
    box grown by *expand* about its centre, a node every half kernel from its
    low corner (STalign's ``velocity_grid``)."""
    held = []
    for axis in (1, 0):
        low = frame.origin_um[axis]
        high = low + (frame.source.shape[2 - axis] - 1) * frame.spacing_um[axis]
        centre, half = (low + high) * 0.5, 0.5 * (high - low) * expand
        held.append(np.arange(centre - half, centre + half, kernel_um * 0.5, dtype=np.float64))
    return held


def _named(value: Any) -> str:
    """A callable as a record keeps it."""
    return str(getattr(value, "__name__", type(value).__name__))
