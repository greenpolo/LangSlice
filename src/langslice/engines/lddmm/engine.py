"""LDDMM as a registration method: :class:`LDDMMRegistration`."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    Metric,
    RegistrationResult,
    channels,
    collapsed,
    moving_scale,
    resampled,
)
from langslice.core.geometry.transforms import AffineTransform, CompositeTransform, Transform
from langslice.engines.devices import on_gpu, parallel_fits, resolve_device
from langslice.engines.lddmm.steps import (
    STEPS,
    VOLUME,
    Landmarks,
    SourceGrid,
    affine_steps,
    intensity_scale,
    regularizer_sd,
    smoothing_kernel,
    stable_step,
    volume_steps,
)
from langslice.runtime.slots import gpu_turn

MixtureCall = Callable[..., Any]
"""``mixture(residual, fixed, observed)`` of torch tensors ``(1, C, H, W)``
(``observed`` ``(1, 1, H, W)``) returning a
:class:`~langslice.engines.stackfit.mixture.MixtureWeights`."""

VERSION = "LangSlice LDDMM (STalign 2.0 energy and steps)"


@dataclass(frozen=True)
class _Frame:
    """Where a fit samples: the source image ``(K, *spatial)`` with its origin and pixel step in the
    field's micrometres (x first), the affine *to_field* from fixed points to those micrometres,
    and, for an affine initial transform, *start* (it) and *from_moving* (moving points to the
    field's micrometres); for another, *reads* (it, through which the source was read).
    """

    source: np.ndarray
    origin_um: tuple[float, ...]
    spacing_um: tuple[float, ...]
    to_field: AffineTransform
    start: AffineTransform | None = None
    from_moving: AffineTransform | None = None
    reads: Transform | None = None

    @property
    def dimension(self) -> int:
        """The velocity's axes: the source's."""
        return self.source.ndim - 1


@dataclass(frozen=True)
class LDDMMRegistration:
    """LDDMM (STalign 2.0's fit) of a 2-D moving image, or a 3-D volume, to a 2-D fixed one.

    The transform is a ``stackfit`` velocity field (smooth velocities flowed in a few steps, so it
    bends without folding) in the moving image's frame, taken after the initial transform; the
    moving image is matched to the fixed one in the fixed image's intensities (a gain and an
    offset per channel) and compared by mean squares, and the regularizer charges the velocity's
    ``(1 - a^2 Laplacian)^p`` norm. A 3-D moving image (an atlas volume) needs an affine initial
    transform that embeds the fixed plane in it: the velocity is then 3-D, the regularizer's
    weight and the steps are STalign's 3-D ones. An initial transform that is not affine reads
    the moving image onto the fixed grid first. Pixels are weighted 1 (a fixed mask's where
    given), or by a *mixture* of matching, background and artifact classes.

    Parameters
    ----------
    kernel_um
        The width ``a`` of the kernel that smooths the velocity, um: the scale below which the
        transform does not bend.
    displacement_um
        The expected displacement, um: the regularizer's weight is chosen so the prior allows
        displacements of about this size (STalign's ``sigma_disp``).
    time_steps
        The velocity fields flowed through, one after another (``nt``).
    iterations
        Gradient steps.
    matching_sd
        The matching term's standard deviation (``sigmaM``), in the fixed image's intensity.
    learning_rate
        The velocity's gradient step (``epV``); None takes STalign's: scaled to the matching
        term's curvature, lowered to what keeps the descent stable.
    regularizer_sd
        The regularizer's standard deviation (``sigmaR``); None takes it from *displacement_um*.
    power
        The regularizer's power ``p`` of ``(1 - a^2 Laplacian)``.
    expand
        How far the velocity grid reaches: the moving image's box grown by this factor about its
        centre; its nodes are half a kernel apart.
    contrast_order
        The order of the polynomial that maps the moving image into the fixed image's intensities
        (1: a gain and an offset).
    contrast_ridge
        The ridge added to that least-squares fit; its coefficients are held through each step's
        gradient, as STalign holds them.
    mixture
        The pixel weighting (``stackfit.mixture.mixture_weights``, or a callable of the same
        arguments); None weighs every pixel alike.
    mixture_start, mixture_every
        The first step after which the mixture weighs the pixels, and the steps between weighings.
    starting_weight
        The matching weight before the mixture's first weighing.
    refit_affine
        Whether the affine initial transform is fitted with the velocity (a plain gradient step on
        its linear part and shift, ten times smaller while the velocity moves); the result is that
        affine's inverse after the velocity's transform. Needs an affine initial transform.
    affine_learning_rate
        The steps on the affine's linear part and shift (``epL``, ``epT``); None takes STalign's,
        chosen from the images in 2-D, fixed in 3-D.
    affine_step_control
        Whether each affine parameter's step is scaled by its own multiplier
        (:data:`~langslice.engines.lddmm.steps.VOLUME`), halved when its gradient turns and grown
        while it keeps its sign: STalign's 3-D default.
    fixed_points, moving_points
        Landmark pairs, physical points of the fixed and the moving image (``(n, 2)``, ``(n, 3)``
        for an atlas plane), the same pair on each row; None without landmarks. They add STalign's
        point term (each moving point flowed forward and taken by the initial transform, near its
        fixed point); 2-D moving images only.
    landmark_sd_um
        How far a landmark pair may stay apart (``sigmaP``), in the fixed image's units (um of the
        atlas plane for a moving atlas plane: see :meth:`register`; the moving image's units at
        the fixed image's scale under an initial transform that is not affine, whose moving
        points are found through it): one for every pair, or ``(n,)``, one per pair, so a pair
        held surer pulls harder (its term weighs ``1 / sd^2``).
    device
        ``auto`` (the GPU when torch sees one), ``cpu``, ``cuda`` or a numbered GPU; float32 on a
        GPU, float64 on the CPU.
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
    affine_step_control: bool = False
    fixed_points: np.ndarray | None = field(default=None, hash=False)
    moving_points: np.ndarray | None = field(default=None, hash=False)
    landmark_sd_um: float | np.ndarray = field(default=20.0, hash=False)
    device: str = "auto"

    @property
    def parallel_fits(self) -> int:
        """Sections fitted together (:func:`~langslice.engines.devices.parallel_fits`): a fit
        spends a third of its time on the CPU and launches small kernels, so four together take
        about 40% less time a section than one alone."""
        return parallel_fits(self.device)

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

        *fixed* is 2-D on an axis-aligned grid, one channel or several; *moving* any 2-D image, or a
        3-D volume under an affine initial transform that embeds the fixed plane in it, with any
        number of channels, all mapped into each fixed channel's intensity. *metric* is None or
        ``mean_squares`` (one for every channel), or a callable ``metric(moving, fixed, weight)`` of
        torch tensors ``(1, C, H, W)`` (``weight`` ``(1, 1, H, W)``) returning a ``(1,)`` loss in
        place of mean squares. *regularizer* is a callable of the
        :class:`~langslice.engines.stackfit.velocity.VelocityField` whose loss is added each step.
        *weights* weigh the fixed channels (each 1). *fixed_mask* (an array on the fixed grid or an
        ``Image`` in fixed space) and *moving_mask* (an array on the moving grid or an ``Image`` in
        moving space, read where each fixed pixel lands) leave pixels out of the matching term.

        A moving atlas plane (a 2-D image in a 3-D space, ``job.atlas.reslice``) refits the affine
        and pulls landmarks in the plane's own micrometres from its first pixel, the fixed image
        taken at the plane's scale (moving units per fixed unit at its centre); the result maps
        into the 3-D space.
        """
        if metric is not None and metric != "mean_squares" and not callable(metric):
            raise ValueError("an LDDMM metric is mean_squares or a callable")
        if regularizer is not None and not callable(regularizer):
            raise ValueError("an LDDMM regularizer is a callable of the velocity field")
        initial = AffineTransform.identity(2) if initial_transform is None else initial_transform
        landmarks = self.fixed_points is not None or self.moving_points is not None
        affine = collapsed(initial)
        if (
            (self.refit_affine or landmarks)
            and affine is not None
            and moving.dimension == 2
            and moving.physical_dimension == 3
        ):
            return _in_plane(
                self,
                fixed,
                moving,
                affine,
                fixed_mask=fixed_mask,
                moving_mask=moving_mask,
                metric=metric,
                regularizer=regularizer,
                weights=weights,
            )
        started = time.perf_counter()
        linear = fixed.affine[:2, :2]
        if fixed.dimension != 2 or fixed.physical_dimension != 2 or linear[0, 1] or linear[1, 0]:
            raise ValueError("the fixed image is 2-D on an axis-aligned grid")
        values = channels(fixed).transpose(2, 0, 1).astype(np.float64)
        count = values.shape[0]
        channel_weights = np.ones(count) if weights is None else np.asarray(weights, np.float64)
        if channel_weights.shape != (count,):
            raise ValueError(f"weights has {channel_weights.size} entries for {count} channels")
        frame = _frame(fixed, moving, initial)
        if self.refit_affine and (
            frame.start is None or moving.physical_dimension != moving.dimension
        ):
            raise ValueError("refit_affine needs an affine and a moving image in its own space")
        if landmarks and frame.start is not None and moving.physical_dimension != moving.dimension:
            raise ValueError("landmarks under an affine need a moving image in its own space")
        if landmarks and frame.dimension != 2:
            raise ValueError("landmarks pull a 2-D moving image")
        if landmarks and (
            self.fixed_points is None
            or self.moving_points is None
            or np.shape(self.fixed_points)[-1:] != (2,)
            or np.shape(self.moving_points) != (len(self.fixed_points), moving.physical_dimension)
        ):
            raise ValueError(
                "fixed_points (n, 2) and moving_points (n, the moving space's axes) are the same "
                "pairs"
            )
        if landmarks:
            pair_sd(self.landmark_sd_um, len(np.asarray(self.fixed_points)))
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
        if frame.dimension == 3:
            assert frame.from_moving is not None
            transform = velocity.transform(frame=frame.from_moving) @ initial
        else:
            transform = initial @ velocity.transform(frame=to_field)
        record["runtime_s"] = round(time.perf_counter() - started, 2)
        return RegistrationResult(
            transform=transform,
            method=type(self).__name__,
            version=f"{VERSION}; {record['device']}",
            runtime_s=time.perf_counter() - started,
            parameters={"LDDMMRegistration": record},
        )


def _in_plane(
    method: LDDMMRegistration,
    fixed: Image,
    moving: Image,
    initial: AffineTransform,
    *,
    fixed_mask: Image | np.ndarray | None,
    moving_mask: Image | np.ndarray | None,
    metric: Any,
    regularizer: Any,
    weights: Sequence[float] | None,
) -> RegistrationResult:
    """The fit of a moving atlas plane in the plane's own micrometres (:meth:`register`); the
    deformation stays the transform's first step, in the fixed image's own units."""
    from langslice.engines.stackfit.velocity import VelocityTransform

    spacing = moving.spacing
    into = AffineTransform(np.diag([*spacing, 1.0])) @ AffineTransform(moving.affine).inverse()
    out = AffineTransform(moving.affine @ np.diag([1.0 / spacing[0], 1.0 / spacing[1], 1.0]))
    assert isinstance(into, AffineTransform)
    scale = moving_scale(initial, fixed)
    fixed_weight = _fixed_weight(fixed_mask, fixed)
    if isinstance(moving_mask, Image):
        moving_mask = _read_on(moving_mask, moving)
    points = method.moving_points
    if points is not None and np.shape(points)[-1:] != (3,):
        raise ValueError("moving_points on an atlas plane are (n, 3) points of the atlas")
    held = replace(
        method,
        fixed_points=None
        if method.fixed_points is None
        else np.asarray(method.fixed_points, np.float64) * scale,
        moving_points=None if points is None else into.transform_points(np.asarray(points, float)),
    )
    result = held.register(
        Image(fixed.array, np.diag([scale, scale, 1.0]) @ fixed.affine),
        Image(moving.array, np.diag([*spacing, 1.0])),
        initial_transform=into @ initial @ AffineTransform(np.diag([1 / scale, 1 / scale, 1.0])),
        fixed_mask=fixed_weight,
        moving_mask=moving_mask,
        metric=metric,
        regularizer=regularizer,
        weights=weights,
    )
    to_scaled = AffineTransform(np.diag([scale, scale, 1.0]))
    assert isinstance(result.transform, CompositeTransform)
    warp, *rest = result.transform.transforms
    assert isinstance(warp, VelocityTransform)
    first = VelocityTransform(
        warp.velocity,
        warp.low_um,
        warp.high_um,
        AffineTransform(warp.frame.matrix @ to_scaled.matrix),
        inverted=warp.inverted,
    )
    return replace(result, transform=CompositeTransform((first, to_scaled, *rest, out)))


def _frame(fixed: Image, moving: Image, initial: Transform) -> _Frame:
    """The source a fit samples and the frame of its velocity."""
    affine = collapsed(initial)
    if affine is not None and moving.dimension in (2, 3):
        reads, axes = moving.physical_dimension, moving.dimension
        columns = moving.affine[:reads, :axes]
        spacing = tuple(float(np.linalg.norm(columns[:, k])) for k in range(axes))
        to_index = AffineTransform(moving.affine).inverse()
        from_moving = AffineTransform(np.diag([*spacing, 1.0])) @ to_index
        held = from_moving @ affine
        assert isinstance(held, AffineTransform) and isinstance(from_moving, AffineTransform)
        values = np.asarray(moving.array, np.float64)
        if values.ndim == axes:
            values = values[..., None]
        return _Frame(
            source=np.ascontiguousarray(np.moveaxis(values, -1, 0)),
            origin_um=(0.0,) * axes,
            spacing_um=spacing,
            to_field=held,
            start=affine,
            from_moving=from_moving,
        )
    if moving.dimension != 2:
        raise ValueError("a 3-D moving image is fitted under an affine initial transform")
    on_fixed = np.asarray(resampled(moving, initial, fixed), dtype=np.float64)
    if on_fixed.ndim == 2:
        on_fixed = on_fixed[..., None]
    scale = moving_scale(initial, fixed)
    origin = fixed.origin
    spacing = np.diag(fixed.affine[:2, :2])
    return _Frame(
        source=on_fixed.transpose(2, 0, 1),
        origin_um=(float(origin[0] * scale), float(origin[1] * scale)),
        spacing_um=(float(spacing[0] * scale), float(spacing[1] * scale)),
        to_field=AffineTransform(np.diag([scale, scale, 1.0])),
        reads=initial,
    )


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
    if frame.start is None:
        return np.asarray(resampled(held, initial, fixed), np.float64)
    return _read_on(held, moving)


def _read_on(mask: Image, moving: Image) -> np.ndarray:
    """*mask*'s values at *moving*'s pixels (0 off the mask), read linearly."""
    if mask.shape == moving.shape and np.array_equal(mask.affine, moving.affine):
        return np.asarray(mask.array, np.float64)
    points = moving.index_to_physical(moving.index_grid())
    return np.asarray(mask.values_at(points, order=1, fill=0.0), np.float64)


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
    """The fitted velocity field, the refitted affine if any, and the record of how it ran."""
    import torch

    from langslice.engines.stackfit.velocity import VelocityField

    device = resolve_device(method.device)
    dtype = torch.float32 if on_gpu(device) else torch.float64
    dims = frame.dimension
    pixels = fixed.index_to_physical(fixed.index_grid()).reshape(-1, 2)
    points = frame.to_field.transform_points(pixels)
    embedding = frame.to_field.matrix[:dims, :2]
    area = math.sqrt(abs(float(np.linalg.det(embedding.T @ embedding))))
    spacing = np.diag(fixed.affine[:2, :2])
    pixel_um = float(math.sqrt(abs(spacing[0] * spacing[1]) * area))
    per_axis = (abs(float(spacing[1])), abs(float(spacing[0])))
    lengths = np.linalg.norm(embedding, axis=0)
    in_field = (per_axis[0] * float(lengths[1]), per_axis[1] * float(lengths[0]))
    nodes = _nodes(frame, method.expand, method.kernel_um)
    sd_r = (
        regularizer_sd(
            method.displacement_um,
            kernel_um=method.kernel_um,
            time_steps=method.time_steps,
            pixel_um=pixel_um,
            matching_sd=method.matching_sd,
            tissue_intensity=intensity_scale(values),
            dimension=dims,
        )
        if method.regularizer_sd is None
        else float(method.regularizer_sd)
    )
    velocity = VelocityField(
        tuple(float(axis[0]) for axis in nodes[::-1]),
        tuple(float(axis[-1]) for axis in nodes[::-1]),
        kernel_um=method.kernel_um,
        spacing_um=method.kernel_um * 0.5,
        steps=method.time_steps,
        power=method.power,
        margin_um=0.0,
        device=device,
        dtype=dtype,
    )
    if tuple(velocity.whitened_velocity.shape[-dims:]) != tuple(len(axis) for axis in nodes):
        raise RuntimeError("the velocity grid lost a node")
    cell = float(np.prod(velocity.spacing_um))
    if dims == 3:
        step = volume_steps(sd_r, cell) if method.learning_rate is None else method.learning_rate
        return _descend(
            method,
            values,
            frame,
            fixed,
            velocity,
            _Rates(float(step), (VOLUME.linear_step, VOLUME.translation_step), sd_r),
            fixed_weight=fixed_weight,
            moving_weight=moving_weight,
            channel_weights=channel_weights,
            metric=metric,
            regularizer=regularizer,
            pairs=None,
        )
    source_grid = SourceGrid(
        frame.source,
        (frame.origin_um[1], frame.origin_um[0]),
        (frame.spacing_um[1], frame.spacing_um[0]),
    )
    pairs = _pairs(method, frame, fixed)
    step = (
        stable_step(
            values,
            source_grid,
            points[:, ::-1],
            pixel_um=in_field,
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
    if method.refit_affine and method.affine_learning_rate is None:
        affine_rates = _affine_rates(method, values, source_grid, points, per_axis, frame)
    return _descend(
        method,
        values,
        frame,
        fixed,
        velocity,
        _Rates(step, affine_rates, sd_r),
        fixed_weight=fixed_weight,
        moving_weight=moving_weight,
        channel_weights=channel_weights,
        metric=metric,
        regularizer=regularizer,
        pairs=pairs,
    )


@dataclass(frozen=True)
class _Rates:
    """The steps a fit takes: on the velocity, on the affine's linear part and shift, and the
    regularizer's standard deviation.
    """

    velocity: float
    affine: tuple[float, float]
    regularizer_sd: float


def _descend(
    method: LDDMMRegistration,
    values: np.ndarray,
    frame: _Frame,
    fixed: Image,
    velocity: Any,
    rates: _Rates,
    *,
    fixed_weight: np.ndarray | None,
    moving_weight: np.ndarray | None,
    channel_weights: np.ndarray,
    metric: Callable[..., Any] | None,
    regularizer: Callable[[Any], Any] | None,
    pairs: _Pairs | None,
) -> tuple[Any, AffineTransform | None, dict[str, Any]]:
    """STalign's gradient descent of the energy from the chosen steps.

    The velocity takes its plain gradient step here (``torch.optim.SGD``'s own arithmetic, bit for
    bit): making a torch optimizer imports torch's compiler, a second of every process's first
    fit.
    """
    import torch

    from langslice.engines.graphs import run_steps
    from langslice.engines.stackfit import losses
    from langslice.engines.stackfit.velocity import bilinear_read, inverse_flow

    device = velocity.whitened_velocity.device
    dtype = velocity.whitened_velocity.dtype
    dims = frame.dimension
    height, width = values.shape[1:]
    pixels = fixed.index_to_physical(fixed.index_grid()).reshape(-1, 2)
    points = frame.to_field.transform_points(pixels)
    step, sd_r = rates.velocity, rates.regularizer_sd
    affine_rates = (
        rates.affine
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
    lifted = tensor(np.concatenate([pixels, np.zeros((len(pixels), dims - 2))], 1))
    from_moving = None if frame.from_moving is None else tensor(frame.from_moving.matrix)
    square = frame.from_moving is not None and frame.from_moving.matrix.shape == (dims + 1,) * 2
    moving_to_fixed = (
        None
        if frame.start is None or not square
        else tensor(np.linalg.inv(_lifted(frame.start.matrix))).requires_grad_(method.refit_affine)
    )
    control = _StepControl.start(dims, tensor) if method.affine_step_control else None
    origin = tensor(np.asarray(frame.origin_um))
    reach = tensor((np.asarray(frame.source.shape[:0:-1]) - 1.0) * np.asarray(frame.spacing_um))
    sampled_shape = (1, height, width, 2) if dims == 2 else (1, 1, height, width, 3)
    reach = reach.clamp_min(1e-12)
    pixel_weight = torch.full_like(observed, float(method.starting_weight))
    whitened = velocity.whitened_velocity
    field_points = None if pairs is None else tensor(pairs.field_points)[None]
    fixed_points = None if pairs is None else tensor(pairs.fixed_points)
    pair_variance = (
        None
        if pairs is None
        else tensor(pair_sd(method.landmark_sd_um, len(pairs.fixed_points)) ** 2)
    )
    matched_held = torch.zeros_like(fixed_t)
    energy_held = torch.zeros(2, dtype=dtype, device=device)

    def iterate() -> None:
        whitened.grad = None
        placed = points_t
        if method.refit_affine:
            assert moving_to_fixed is not None and from_moving is not None
            into = from_moving @ torch.linalg.inv_ex(moving_to_fixed).inverse
            placed = (lifted @ into[:dims, :dims].T + into[:dims, dims])[None]
        moved = velocity.transform_points(placed)
        unit = ((moved - origin) / reach * 2.0 - 1.0).reshape(sampled_shape)
        read = bilinear_read(source, unit).reshape(1, -1, height, width)
        weight = observed * pixel_weight
        if moving_held is not None:
            landed = bilinear_read(moving_held, unit).reshape(1, 1, height, width)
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
        if field_points is not None and fixed_points is not None and pair_variance is not None:
            carried = inverse_flow(
                field_points, velocity.velocity(), velocity.low_um, velocity.high_um
            )[0]
            landed = carried
            if moving_to_fixed is not None and from_moving is not None:
                into = moving_to_fixed @ torch.linalg.inv_ex(from_moving).inverse
                landed = carried @ into[:2, :2].T + into[:2, 2]
            miss = landed - fixed_points
            energy = energy + (miss.square().sum(-1) / (2.0 * pair_variance)).sum()
        if regularizer is not None:
            energy = energy + regularizer(velocity)
        energy.backward()
        assert whitened.grad is not None
        with torch.no_grad():
            whitened.add_(whitened.grad, alpha=-step)
        if method.refit_affine:
            assert moving_to_fixed is not None and moving_to_fixed.grad is not None
            with torch.no_grad():
                gradient = moving_to_fixed.grad[:dims]
                if control is not None:
                    gradient = gradient * control.multipliers(gradient)
                moving_to_fixed[:dims, :dims] -= (
                    affine_rates[0] / STEPS.affine_slowdown * gradient[:, :dims]
                )
                moving_to_fixed[:dims, dims] -= (
                    affine_rates[1] / STEPS.affine_slowdown * gradient[:, dims]
                )
                moving_to_fixed.grad = None
        with torch.no_grad():
            matched_held.copy_(matched)
            energy_held.copy_(torch.stack([matching, smoothness]))

    energies: dict[str, Any] = {}

    def after(iteration: int) -> None:
        if iteration == 0:
            energies["first"] = energy_held.clone()
        due = iteration - method.mixture_start
        if method.mixture is not None and due >= 0 and due % method.mixture_every == 0:
            residual = matched_held - fixed_t
            pixel_weight.copy_(method.mixture(residual, fixed_t, observed).matching.detach())

    count = int(method.iterations)
    with gpu_turn(device) as turn:
        run_steps(
            iterate,
            count,
            torch.device(device),
            metric is None and regularizer is None,
            lambda k: after(k - 1) if k else None,
        )
        if count:
            after(count - 1)
            energies["last"] = energy_held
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
        "velocity_grid": [int(n) for n in velocity.whitened_velocity.shape[-dims:][::-1]],
        "velocity_spacing_um": method.kernel_um * 0.5,
        "mixture": None if method.mixture is None else _named(method.mixture),
        "metric": "mean_squares" if metric is None else _named(metric),
        "regularizer": None if regularizer is None else _named(regularizer),
        "affine_learning_rate": list(affine_rates) if method.refit_affine else None,
        "landmarks": 0 if pairs is None else len(pairs.fixed_points),
        "energy_first": [float(part) for part in energies["first"]] if energies else None,
        "energy_last": [float(part) for part in energies["last"]] if energies else None,
        "device": f"{device} {str(dtype).replace('torch.', '')}",
        "gpu_wait_s": round(turn.waited_s, 1),
    }
    fitted = None
    if method.refit_affine and moving_to_fixed is not None:
        undone = np.linalg.inv(moving_to_fixed.detach().double().cpu().numpy())
        fitted = AffineTransform(undone if dims == 2 else undone[:, [0, 1, 3]])
    return velocity, fitted, record


def _lifted(start: np.ndarray) -> np.ndarray:
    """A square affine from the fixed plane lifted to the moving space's axes (*start* in 2-D)."""
    if start.shape[0] == start.shape[1]:
        return start
    normal = np.cross(start[:3, 0], start[:3, 1])
    square = np.eye(4)
    square[:3, 0], square[:3, 1], square[:3, 3] = start[:3, 0], start[:3, 1], start[:3, 2]
    square[:3, 2] = normal / np.linalg.norm(normal)
    return square


@dataclass
class _StepControl:
    """STalign's affine step control: a multiplier per affine parameter and the gradient before."""

    scale: Any
    before: Any

    @classmethod
    def start(cls, dims: int, tensor: Callable[[np.ndarray], Any]) -> _StepControl:
        """Every multiplier 1, no gradient before."""
        return cls(tensor(np.ones((dims, dims + 1))), tensor(np.zeros((dims, dims + 1))))

    def multipliers(self, gradient: Any) -> Any:
        """The multipliers after *gradient* ``(d, d + 1)``."""
        import torch

        turned = gradient * self.before
        shrunk = (self.scale * VOLUME.step_shrink).clamp_min(VOLUME.step_floor)
        grown = (self.scale * VOLUME.step_growth).clamp_max(1.0)
        self.scale.copy_(
            torch.where(turned < 0, shrunk, torch.where(turned > 0, grown, self.scale))
        )
        self.before.copy_(gradient)
        return self.scale


@dataclass(frozen=True)
class _Pairs:
    """Landmark pairs as a fit uses them: moving points in um, fixed points, their curvature."""

    field_points: np.ndarray
    fixed_points: np.ndarray
    curvature: Landmarks


def _pairs(method: LDDMMRegistration, frame: _Frame, fixed: Image) -> _Pairs | None:
    """The method's landmark pairs in the frame of the fit; None without. Under an affine the
    moving points are taken into the field and the flowed points back to the fixed image by the
    affine; under another initial transform (the source read through it onto the fixed grid) each
    moving point is the fixed point that transform takes to it, both ends compared in the field's
    micrometres."""
    if method.fixed_points is None or method.moving_points is None:
        return None
    moving_points = np.asarray(method.moving_points, float)
    fixed_points = np.asarray(method.fixed_points, float)
    if frame.start is None:
        assert frame.reads is not None
        field_points = frame.to_field.transform_points(
            _fixed_ends(frame.reads, moving_points, fixed)
        )
        return _Pairs(
            field_points=field_points,
            fixed_points=frame.to_field.transform_points(fixed_points),
            curvature=Landmarks(
                field_points[:, ::-1], _curvatures(np.eye(2), method, fixed_points)
            ),
        )
    assert frame.from_moving is not None
    field_points = frame.from_moving.transform_points(moving_points)
    to_fixed = (
        np.linalg.inv(frame.start.matrix)[:2, :2] @ np.linalg.inv(frame.from_moving.matrix)[:2, :2]
    )
    held = to_fixed[::-1, ::-1]
    return _Pairs(
        field_points=field_points,
        fixed_points=fixed_points,
        curvature=Landmarks(
            field_points[:, ::-1], _curvatures(held.T @ held, method, fixed_points)
        ),
    )


def pair_sd(given: float | np.ndarray, pairs: int) -> np.ndarray:
    """``(pairs,)``: *given* (``landmark_sd_um``, one for every pair or one per pair) for each pair.
    ``ValueError`` for another count, or a spread that is not positive and finite."""
    held = np.asarray(given, dtype=np.float64)
    if held.ndim == 0:
        held = np.full(pairs, float(held))
    if held.shape != (pairs,) or not np.all(np.isfinite(held)) or np.any(held <= 0):
        raise ValueError(
            f"landmark_sd_um is one positive number or one per pair ({pairs}); got shape "
            f"{np.shape(given)}"
        )
    return held


def _curvatures(
    metric: np.ndarray, method: LDDMMRegistration, fixed_points: np.ndarray
) -> np.ndarray:
    """``(n, 3)``: each pair's ``(S00, S01, S11)`` of *metric* over its ``sigmaP^2``."""
    variance = pair_sd(method.landmark_sd_um, len(fixed_points)) ** 2
    entries = np.array([metric[0, 0], metric[0, 1], metric[1, 1]], dtype=np.float64)
    return entries[None, :] / variance[:, None]


INVERSE_STEPS = 6
"""Gauss-Newton steps that refine a moving point's fixed end from its nearest fixed pixel."""


def _fixed_ends(initial: Transform, moving_points: np.ndarray, fixed: Image) -> np.ndarray:
    """``(n, 2)``: the fixed point *initial* takes to each moving point, from the fixed pixel it
    takes nearest by Gauss-Newton steps on the transform's local Jacobian."""
    pixels = fixed.index_to_physical(fixed.index_grid()).reshape(-1, 2)
    landed = initial.transform_points(pixels)
    steps = np.abs(np.diag(fixed.affine[:2, :2]))
    found = []
    for target in moving_points:
        point = pixels[int(np.argmin(((landed - target) ** 2).sum(-1)))]
        for _ in range(INVERSE_STEPS):
            probes = np.stack([point, point + [steps[0], 0.0], point + [0.0, steps[1]]])
            here, across, down = initial.transform_points(probes)
            jacobian = np.stack([(across - here) / steps[0], (down - here) / steps[1]], 1)
            delta, *_ = np.linalg.lstsq(jacobian, target - here, rcond=None)
            point = point + delta
        found.append(point)
    return np.asarray(found, np.float64).reshape(-1, 2)


def _affine_rates(
    method: LDDMMRegistration,
    values: np.ndarray,
    source: SourceGrid,
    points: np.ndarray,
    pixel_um: tuple[float, float],
    frame: _Frame,
) -> tuple[float, float]:
    """STalign's steps on the affine in (row, column) order."""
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
    """The velocity grid's nodes, um: the source's box grown by *expand*, a node per half kernel."""
    held = []
    dims = frame.dimension
    for axis in reversed(range(dims)):
        low = frame.origin_um[axis]
        high = low + (frame.source.shape[dims - axis] - 1) * frame.spacing_um[axis]
        centre, half = (low + high) * 0.5, 0.5 * (high - low) * expand
        held.append(np.arange(centre - half, centre + half, kernel_um * 0.5, dtype=np.float64))
    return held


def _named(value: Any) -> str:
    """A callable as a record keeps it."""
    return str(getattr(value, "__name__", type(value).__name__))
