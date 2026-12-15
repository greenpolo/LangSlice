"""emlddmm's stack fit as a registration method: :class:`StackLDDMMRegistration`.

emlddmm (Tward et al., Front Neurosci 14:52, 2020; its slice-matching fit of
serial sections, twardlab/emlddmm) registers a 3-D moving image (the atlas
volume) to a fixed stack of sections in one energy, built here on
``stackfit``'s pieces. A fixed point ``(depth, row, column)`` of slice ``k``
is moved in its plane by the slice's rigid motion (``A2d``, a 2-D affine
projected onto rotations after every step), then by the stack's 3-D affine
(``A``, a moving point to a fixed one, so its inverse is taken), then by the
inverse of the flow of a 3-D :class:`~langslice.engines.stackfit.velocity.VelocityField`,
and the moving image is read there. The energy is emlddmm's,

``E = DJ / 2 sum_x W0 WM (f(I(phi^-1 A^-1 A2d^-1 x)) - J(x))^2 / sigmaM^2
+ DV / (2 nt sigmaR^2) sum_t |L v_t|^2``,

with ``f`` the moving image mapped into the fixed intensities in blocks of
the stack (``contrast_block``, one gain and offset per channel and block,
:func:`~langslice.engines.stackfit.losses.intensity_matched`, held through
each step's gradient), ``W0`` the fixed mask and ``WM`` each pixel's share
of the matching class of a three-class mixture recomputed every
``mixture_every`` steps (:func:`~langslice.engines.stackfit.mixture.mixture_weights`,
one round, the classes' spreads fixed, their shares the last weighing's, the
background and artifact means given or the fixed image's 0.1 and 99.9
percentiles).

The steps are emlddmm's gradient descent: the velocity steps by
``learning_rate`` along its gradient smoothed by the kernel and by a second,
narrow kernel a tenth of a moving voxel wide; the affine and each slice
motion step by ``affine_learning_rate`` and ``slice_learning_rate`` along
their gradients raised by the metric the moving grid's voxel positions pull
back (``sum_x (E_i x) . (E_j x)`` over the voxels, so the affine's step is
measured about the moving space's origin: centre the moving image's physical
points). Every ``reduce_every`` steps the velocity's and the affine's steps
shrink by ``reduce_factor`` when the largest velocity, the affine's shift or
its linear part has turned back and forth. With ``lock_slice_axis`` the
affine's first row (the stack's depth) keeps its start, so the planes stay
where the initial transform puts them; without ``out_of_plane`` the velocity
is projected onto the planes after every step; an ``up_vector`` (a moving
direction) is turned back to point up the stack's rows after every step, the
turn taken out of the slice motions. Each slice motion takes the affine's
in-plane shift after every step.

The fit runs over a pyramid: level ``l`` shrinks the moving image by
``moving_shrink_factors[l]`` (block means) and the fixed stack and its mask
by ``fixed_shrink_factors[l]`` (means weighed by the mask) and takes
``iterations[l]`` steps from where the level before ended.

Both images are 3-D with physical axis ``k`` along array axis ``k`` (the
stack's ``(depth, row, column)`` micrometres; the slices evenly spaced along
the first). The result's transform carries a fixed point to the moving
image: :class:`SliceAffineTransform`, the affine's inverse, then the flow
(a :class:`~langslice.engines.stackfit.velocity.VelocityTransform`); its
parameters hold the affine, the slice motions, the weights and the energy.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import Metric, RegistrationResult
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.engines._shared.devices import resolve_device
from langslice.runtime.slots import gpu_turn

VERSION = "LangSlice stack LDDMM (emlddmm 9c4dc80 slice-matching energy and steps)"

REVERSED = np.array(
    [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
)
"""The physical point ``(depth, row, column)`` as the velocity field's ``(x, y, z)``."""


@dataclass(frozen=True)
class _Numbers:
    """emlddmm's constants the method does not expose.

    ``contrast_ridge`` scales the identity added to each block's
    least-squares system (by its largest entry plus one); ``mixture_start``
    are the starting shares of the matching, artifact and background classes;
    ``mean_quantiles`` the fixed image's quantiles taken for the background
    and the artifact mean when none is given; ``turn_history`` the records a
    turn back and forth is read from.
    """

    contrast_ridge: float = 1e-7
    mixture_start: tuple[float, float, float] = (0.8, 0.1, 0.1)
    mean_quantiles: tuple[float, float] = (0.001, 0.999)
    turn_history: int = 4


NUMBERS = _Numbers()


class SliceAffineTransform(Transform):
    """A 2-D affine per slice of a stack, ITK's ``Transform`` of 3-D stack
    points ``(depth, row, column)``: each point's ``(row, column)`` moved by
    the affine (``(3, 3)``, on ``(row, column)``) of the slice whose depth is
    nearest, its depth kept."""

    def __init__(self, depths_um: npt.ArrayLike, matrices: npt.ArrayLike) -> None:
        self.depths_um = np.asarray(depths_um, dtype=np.float64)
        self.matrices = np.asarray(matrices, dtype=np.float64)
        if self.matrices.shape != (len(self.depths_um), 3, 3):
            raise ValueError("a slice affine transform holds one (3, 3) affine per depth")

    def transform_points(self, points: npt.ArrayLike) -> np.ndarray:
        held = np.asarray(points, dtype=np.float64)
        if held.shape[-1:] != (3,):
            raise ValueError(f"the transform reads points (..., 3); got {held.shape}")
        flat = held.reshape(-1, 3)
        nearest = np.abs(flat[:, :1] - self.depths_um[None]).argmin(axis=1)
        chosen = self.matrices[nearest]
        moved = np.einsum("nij,nj->ni", chosen[:, :2, :2], flat[:, 1:]) + chosen[:, :2, 2]
        return np.concatenate([flat[:, :1], moved], axis=1).reshape(held.shape)

    def inverse(self) -> SliceAffineTransform:
        return SliceAffineTransform(self.depths_um, np.linalg.inv(self.matrices))


@dataclass(frozen=True)
class StackLDDMMRegistration:
    """emlddmm's slice-matching LDDMM of a 3-D moving image to a fixed stack
    (module text). The defaults are emlddmm's published mouse serial-section
    example's.

    Parameters
    ----------
    kernel_um
        The width ``a`` of the kernel that smooths the velocity, um.
    velocity_spacing_um
        The velocity grid's node spacing (``dv``), um.
    velocity_expand
        How far the velocity grid reaches past the moving image, a fraction
        of its extent on each side (``v_expand_factor``).
    regularizer_sd
        The regularizer's standard deviation (``sigmaR``).
    time_steps
        The velocity fields flowed through (``nt``).
    power
        The regularizer's power ``p`` of ``(1 - a^2 Laplacian)``.
    preconditioner_voxels
        The narrow kernel's width in moving voxels (``aprefactor``).
    iterations
        The steps at each level.
    moving_shrink_factors, fixed_shrink_factors
        Each level's shrink factor per axis of the moving and the fixed image.
    learning_rate
        The velocity's step (``ev``).
    warp_start
        The step of each level from which the velocity moves (``v_start``).
    affine_learning_rate
        The affine's step (``eA``); 0 holds it.
    slice_learning_rate
        The slice motions' step (``eA2d``); 0 holds them.
    slice_start
        The motions step after this step of each level.
    contrast_block
        The block of the contrast map, voxels per stack axis; None maps each
        slice whole.
    mixture_every
        The steps between weighings of the mixture.
    matching_sd, background_sd, artifact_sd
        The classes' spreads (``sigmaM``, ``sigmaB``, ``sigmaA``).
    background_mean, artifact_mean
        The classes' means, one number or one per channel (``muB``, ``muA``);
        None takes the fixed image's quantile (module text).
    lock_slice_axis, out_of_plane, up_vector
        The plane's constraints (module text).
    reduce_every, reduce_factor
        The step reduction (module text).
    device
        ``auto``, ``cpu``, ``cuda`` or a numbered GPU.
    dtype
        ``float64`` or ``float32``.
    """

    kernel_um: float = 500.0
    velocity_spacing_um: float = 1000.0
    velocity_expand: float = 0.2
    regularizer_sd: float = 10000.0
    time_steps: int = 5
    power: float = 2.0
    preconditioner_voxels: float = 0.1
    iterations: tuple[int, ...] = (100, 50, 25)
    moving_shrink_factors: tuple[tuple[int, int, int], ...] = ((4, 4, 4), (2, 2, 2), (1, 1, 1))
    fixed_shrink_factors: tuple[tuple[int, int, int], ...] = ((1, 4, 4), (1, 2, 2), (1, 1, 1))
    learning_rate: float = 1e-2
    warp_start: int = 0
    affine_learning_rate: float = 1e7
    slice_learning_rate: float = 1e5
    slice_start: int = 0
    contrast_block: tuple[int, int, int] | None = (1, 16, 16)
    mixture_every: int = 5
    matching_sd: float = 1.0
    background_sd: float = 2.0
    artifact_sd: float = 5.0
    background_mean: float | tuple[float, ...] | None = None
    artifact_mean: float | tuple[float, ...] | None = None
    lock_slice_axis: bool = False
    out_of_plane: bool = True
    up_vector: tuple[float, float, float] | None = None
    reduce_every: int = 10
    reduce_factor: float = 0.9
    device: str = "auto"
    dtype: str = "float64"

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
        """Register the 3-D *moving* image to the *fixed* stack
        (:class:`~langslice.core.geometry.registration.RegistrationMethod`).

        Both are 3-D, physical axis ``k`` along array axis ``k``, a trailing
        channel axis or none; every moving channel maps into each fixed
        channel. *initial_transform* is a 3-D affine (fixed points to moving
        points; None: the identity). *fixed_mask* is an array on the fixed
        grid, weights 0 to 1. The metric is mean squares; no other metric,
        regularizer, channel weights or moving mask is taken."""
        if metric not in (None, "mean_squares") or regularizer is not None:
            raise ValueError("the stack LDDMM compares by mean squares with its own regularizer")
        if weights is not None or moving_mask is not None:
            raise ValueError("the stack LDDMM takes no channel weights and no moving mask")
        levels = len(self.iterations)
        if (len(self.moving_shrink_factors), len(self.fixed_shrink_factors)) != (levels, levels):
            raise ValueError("iterations and the shrink factors give one entry per level")
        if self.dtype not in ("float64", "float32"):
            raise ValueError(f"dtype is float64 or float32; got {self.dtype!r}")
        started = time.perf_counter()
        initial = AffineTransform.identity(3) if initial_transform is None else initial_transform
        if not isinstance(initial, AffineTransform) or initial.matrix.shape != (4, 4):
            raise ValueError("the initial transform is a 3-D affine")
        fixed_axes = _axes(fixed, "fixed")
        moving_axes = _axes(moving, "moving")
        stack = _values(fixed)
        mask = (
            np.ones(stack.shape[1:])
            if fixed_mask is None
            else np.asarray(
                fixed_mask.array if isinstance(fixed_mask, Image) else fixed_mask, np.float64
            )
        )
        if mask.shape != stack.shape[1:]:
            raise ValueError(f"fixed_mask is {mask.shape}; the fixed image is {stack.shape[1:]}")
        fit = _Fit(
            self, stack, mask, fixed_axes, _steps(fixed), _values(moving), moving_axes, initial
        )
        record = fit.run()
        undone = np.linalg.inv(record["affine"])
        transform = (
            fit.velocity.grid_transform(frame=AffineTransform(REVERSED))
            @ AffineTransform(undone)
            @ SliceAffineTransform(fixed_axes[0], np.linalg.inv(record["slice_affines"]))
        )
        record["runtime_s"] = round(time.perf_counter() - started, 2)
        return RegistrationResult(
            transform=transform,
            method=type(self).__name__,
            version=f"{VERSION}; {record['device']}",
            runtime_s=time.perf_counter() - started,
            parameters={"StackLDDMMRegistration": record},
        )


def _axes(image: Image, name: str) -> list[np.ndarray]:
    """The physical coordinate of each array axis of a 3-D image whose
    physical axis ``k`` runs along array axis ``k`` (:func:`_steps` its
    spacing)."""
    linear = image.affine[:-1, :-1]
    if image.dimension != 3 or image.physical_dimension != 3:
        raise ValueError(f"the {name} image is 3-D in a 3-D space")
    steps = [float(linear[k, 2 - k]) for k in range(3)]
    expected = np.zeros((3, 3))
    for k, step in enumerate(steps):
        expected[k, 2 - k] = step
    if not np.array_equal(linear, expected) or min(steps) <= 0:
        raise ValueError(f"the {name} image's physical axis k runs along its array axis k")
    origin = image.affine[:3, 3]
    return [origin[k] + steps[k] * np.arange(image.shape[k]) for k in range(3)]


def _steps(image: Image) -> list[float]:
    """The spacing of each array axis of an image :func:`_axes` reads."""
    return [float(image.affine[k, 2 - k]) for k in range(3)]


def _values(image: Image) -> np.ndarray:
    """``(C, n0, n1, n2)`` float64: a 3-D image's channels first."""
    held = np.asarray(image.array, dtype=np.float64)
    if held.ndim == 3:
        return held[None]
    if held.ndim == 4:
        return np.moveaxis(held, -1, 0)
    raise ValueError("a stack LDDMM image is 3-D, one channel or several")


def _shrunk_axis(axis: np.ndarray, factor: int) -> np.ndarray:
    """An axis's coordinates averaged in blocks of *factor*, a partial block
    dropped."""
    count = len(axis) // factor
    return axis[: count * factor].reshape(count, factor).mean(axis=1)


def _shrunk(values: Any, factors: Sequence[int]) -> Any:
    """``(C, ...)`` block means over the spatial axes, a partial block dropped."""
    for axis, factor in enumerate(factors):
        if factor > 1:
            count = values.shape[axis + 1] // factor
            values = values.narrow(axis + 1, 0, count * factor)
            values = values.unflatten(axis + 1, (count, factor)).mean(dim=axis + 2)
    return values


def _shrunk_weighed(values: Any, weight: Any, factors: Sequence[int]) -> tuple[Any, Any]:
    """``(C, ...)`` block means weighed by *weight*, one axis after another,
    and the weight's block means."""
    for axis, factor in enumerate(factors):
        if factor > 1:
            count = values.shape[axis + 1] // factor
            blocks = values.narrow(axis + 1, 0, count * factor).unflatten(axis + 1, (count, factor))
            held = weight.narrow(axis, 0, count * factor).unflatten(axis, (count, factor))
            total = held.sum(dim=axis + 1)
            values = (blocks * held[None]).sum(dim=axis + 2) / (total + total.max() * 1e-6)
            weight = total / factor
    return values, weight


def _moments(axes: Sequence[np.ndarray]) -> np.ndarray:
    """``sum_x (x, 1)(x, 1)^T`` over the grid the *axes* span."""
    counts = [len(axis) for axis in axes]
    total = float(math.prod(counts))
    sums = [float(axis.sum()) for axis in axes]
    squares = [float((axis * axis).sum()) for axis in axes]
    dims = len(axes)
    moment = np.empty((dims + 1, dims + 1))
    for k in range(dims):
        moment[k, dims] = moment[dims, k] = sums[k] * total / counts[k]
        for j in range(dims):
            moment[k, j] = (
                squares[k] * total / counts[k]
                if k == j
                else sums[k] * sums[j] * total / (counts[k] * counts[j])
            )
    moment[dims, dims] = total
    return moment


def affine_metric(axes: Sequence[np.ndarray]) -> np.ndarray:
    """``(d (d + 1), d (d + 1))``: the metric an affine's step is raised by,
    emlddmm's: ``sum_x (E_i x) . (E_j x)`` times the voxel's volume over the
    grid the *axes* span, ``E_i`` the affine's parameters in row order."""
    cell = math.prod(float(axis[1] - axis[0]) for axis in axes)
    return np.kron(np.eye(len(axes)), _moments(axes)) * cell


@dataclass
class _Level:
    """One level of the pyramid: the moving image ``(K, n0, n1, n2)`` with
    its box (``low``, ``high``, the velocity's ``(x, y, z)`` order), the
    fixed stack ``(C, S, R, Cc)``, its mask, its points ``(S, R, Cc, 3)``,
    the voxel's volume, the two metrics and the narrow kernel."""

    moving: Any
    low: Any
    high: Any
    fixed: Any
    mask: Any
    points: Any
    cell: float
    affine_metric: Any
    slice_metric: Any
    narrow: Any


@dataclass
class _Fit:
    """One fit of the method's pyramid."""

    method: StackLDDMMRegistration
    stack: np.ndarray
    mask: np.ndarray
    fixed_axes: list[np.ndarray]
    fixed_steps: list[float]
    atlas: np.ndarray
    moving_axes: list[np.ndarray]
    initial: AffineTransform
    energies: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        import torch

        from langslice.engines.stackfit.velocity import VelocityField

        method = self.method
        self.device = resolve_device(method.device)
        self.dtype = torch.float64 if method.dtype == "float64" else torch.float32
        spacing = method.velocity_spacing_um
        low, counts = [], []
        for axis in self.moving_axes:
            reach = (axis[-1] - axis[0]) * method.velocity_expand
            start, stop = axis[0] - reach, axis[-1] + reach
            low.append(float(start))
            counts.append(math.ceil((stop - start) / spacing))
        high = [start + (count - 1) * spacing for start, count in zip(low, counts, strict=True)]
        self.velocity = VelocityField(
            tuple(reversed(low)),
            tuple(reversed(high)),
            kernel_um=method.kernel_um,
            spacing_um=spacing,
            steps=method.time_steps,
            power=method.power,
            margin_um=0.0,
            device=self.device,
            dtype=self.dtype,
        )
        if tuple(self.velocity.whitened_velocity.shape[-3:]) != tuple(counts):
            raise RuntimeError("the velocity grid lost a node")
        matrix = np.linalg.inv(self.initial.matrix)
        self.affine = self.tensor(matrix)
        self.slices = self.tensor(np.tile(np.eye(3), (self.stack.shape[1], 1, 1)))

    def tensor(self, array: npt.ArrayLike) -> Any:
        """*array* on the fit's device and precision."""
        import torch

        return torch.as_tensor(np.asarray(array, np.float64), device=self.device).to(self.dtype)

    def level(self, index: int) -> _Level:
        """The images, points and metrics of level *index*."""
        import torch

        from langslice.engines.stackfit.velocity import kernel_spectrum

        method = self.method
        moving_factors = method.moving_shrink_factors[index]
        fixed_factors = method.fixed_shrink_factors[index]
        moving = _shrunk(self.tensor(self.atlas), moving_factors)
        moving_axes = [
            _shrunk_axis(axis, factor)
            for axis, factor in zip(self.moving_axes, moving_factors, strict=True)
        ]
        fixed, mask = _shrunk_weighed(
            self.tensor(self.stack), self.tensor(self.mask), fixed_factors
        )
        fixed_axes = [
            _shrunk_axis(axis, factor)
            for axis, factor in zip(self.fixed_axes, fixed_factors, strict=True)
        ]
        grid = torch.meshgrid([self.tensor(axis) for axis in fixed_axes], indexing="ij")
        voxel = [float(axis[1] - axis[0]) for axis in moving_axes]
        field_grid = tuple(int(n) for n in self.velocity.whitened_velocity.shape[-3:])
        narrow = kernel_spectrum(
            field_grid,
            tuple(reversed(self.velocity.spacing_um)),
            method.preconditioner_voxels * max(voxel),
            2.0 * method.power,
            self.device,
            self.dtype,
        )
        return _Level(
            moving=moving,
            low=self.tensor([axis[0] for axis in reversed(moving_axes)]),
            high=self.tensor([axis[-1] for axis in reversed(moving_axes)]),
            fixed=fixed,
            mask=mask,
            points=torch.stack(grid, dim=-1),
            cell=math.prod(
                step * factor for step, factor in zip(self.fixed_steps, fixed_factors, strict=True)
            ),
            affine_metric=torch.as_tensor(affine_metric(moving_axes), device=self.device),
            slice_metric=torch.as_tensor(
                np.kron(np.eye(2), _moments(moving_axes[1:])) * voxel[1] * voxel[2],
                device=self.device,
            ),
            narrow=narrow,
        )

    def run(self) -> dict[str, Any]:
        """Every level in turn; the record of the fit."""
        method = self.method
        with gpu_turn(self.device) as turn:
            ends = [
                self.descend(index, int(steps)) for index, steps in enumerate(method.iterations)
            ]
        (matching, artifact, background), means = ends[-1]
        return {
            "affine": self.affine.detach().double().cpu().numpy(),
            "slice_affines": self.slices.detach().double().cpu().numpy(),
            "slice_depths_um": self.fixed_axes[0],
            "matching_weights": matching.detach().float().cpu().numpy(),
            "background_weights": background.detach().float().cpu().numpy(),
            "artifact_weights": artifact.detach().float().cpu().numpy(),
            "background_mean": means[0],
            "artifact_mean": means[1],
            "matching_sd": method.matching_sd,
            "background_sd": method.background_sd,
            "artifact_sd": method.artifact_sd,
            "energy": np.asarray(self.energies, np.float64).reshape(-1, 5),
            "iterations": [int(steps) for steps in method.iterations],
            "device": f"{self.device} {method.dtype}",
            "gpu_wait_s": round(turn.waited_s, 1),
        }

    def means(self, level: _Level) -> tuple[Any, Any]:
        """The background and artifact means per channel: given, or the
        fixed image's quantiles where it is observed."""
        method = self.method
        seen = (level.mask > 0).cpu().numpy()
        found = []
        for given, quantile in zip(
            (method.background_mean, method.artifact_mean), NUMBERS.mean_quantiles, strict=True
        ):
            if given is None:
                values = [
                    float(np.quantile(channel.cpu().numpy()[seen], quantile))
                    for channel in level.fixed
                ]
            else:
                values = list(np.broadcast_to(np.asarray(given, np.float64), (len(level.fixed),)))
            found.append(self.tensor(values))
        return found[0], found[1]

    def descend(self, index: int, steps: int) -> tuple[tuple[Any, Any, Any], tuple[Any, Any]]:
        """Level *index*'s gradient descent from where the fit stands; the
        mixture's final weights (matching, artifact, background) and the
        means it took."""
        import torch

        from langslice.engines.stackfit import losses
        from langslice.engines.stackfit.mixture import mixture_weights

        method = self.method
        level = self.level(index)
        background, artifact = self.means(level)
        rows = level.fixed.shape[1:]
        start = NUMBERS.mixture_start
        shares = [torch.full(rows, share, device=self.device, dtype=self.dtype) for share in start]
        observed = level.mask[:, None]
        fixed = level.fixed.permute(1, 0, 2, 3)
        whitened = self.velocity.whitened_velocity
        cell_v = math.prod(self.velocity.spacing_um)
        velocity_step, affine_step = method.learning_rate, method.affine_learning_rate
        with torch.no_grad():
            undone = torch.linalg.inv(self.slices)
            self.slices[:, :2, 2] += undone[:, :2, :2] @ self.affine[1:3, 3]
            self.affine[1:3, 3] = 0.0
        history: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for step in range(steps):
            affine = self.affine.clone().requires_grad_(True)
            slices = self.slices.clone().requires_grad_(True)
            undone = torch.linalg.inv(slices)
            in_plane = level.points[..., 1:]
            moved = (undone[:, None, None, :2, :2] @ in_plane[..., None])[..., 0] + undone[
                :, None, None, :2, 2
            ]
            points = torch.cat([level.points[..., :1], moved], dim=-1)
            back = torch.linalg.inv(affine)
            carried = points @ back[:3, :3].T + back[:3, 3]
            flowed = self.velocity.transform_points(carried.flip(-1), on_grid=True)
            unit = (flowed - level.low) / (level.high - level.low) * 2.0 - 1.0
            read = torch.nn.functional.grid_sample(
                level.moving[None],
                unit[None],
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0].permute(1, 0, 2, 3)
            weight = (shares[0] * level.mask)[:, None]
            matched = self.contrast(read, fixed, weight)
            spread = [method.matching_sd, method.background_sd, method.artifact_sd]
            per_slice = losses.mean_squares(matched, fixed, weight) * weight.sum(dim=(1, 2, 3))
            matching = per_slice.sum() * level.cell / (2.0 * method.matching_sd**2)
            smoothness = (
                whitened.square().sum()
                * cell_v
                / (method.time_steps * 2.0 * method.regularizer_sd**2)
            )
            energy = matching + smoothness
            if step % method.mixture_every == 0:
                with torch.no_grad():
                    priors = [float((share * level.mask).sum()) for share in shares]
                    found = mixture_weights(
                        matched - fixed,
                        fixed,
                        observed,
                        background=background.expand(fixed.shape[0], -1),
                        artifact=artifact.expand(fixed.shape[0], -1),
                        spreads=(spread[0], spread[1], spread[2]),
                        priors=(priors[0], priors[2], priors[1]),
                        rounds=1,
                        variance=spread[0] ** 2,
                    )
                    shares = [found.matching[:, 0], found.artifact[:, 0], found.background[:, 0]]
            energy.backward()
            self.energies.append(
                [
                    float(index),
                    float(step),
                    float(energy.detach()),
                    float(matching.detach()),
                    float(smoothness.detach()),
                ]
            )
            with torch.no_grad():
                largest = float(self.velocity.velocity().abs().max())
                history.append(
                    (
                        np.asarray(largest),
                        affine[:3, 3].detach().cpu().numpy().copy(),
                        affine[:3, :3].detach().cpu().numpy().reshape(-1).copy(),
                    )
                )
                velocity_step, affine_step = self.reduced(step, history, velocity_step, affine_step)
                self.update(level, step, velocity_step, affine_step, affine, slices, undone)
        return (shares[0], shares[1], shares[2]), (
            background.cpu().numpy().tolist(),
            artifact.cpu().numpy().tolist(),
        )

    def contrast(self, read: Any, fixed: Any, weight: Any) -> Any:
        """The moving image read on the stack ``(S, K, R, Cc)`` in the fixed
        intensities ``(S, C, R, Cc)``: a gain and an offset per channel and
        block (per slice without blocks), fitted where *weight*
        ``(S, 1, R, Cc)`` holds, with emlddmm's ridges (:func:`_slice_ridge`,
        :func:`_block_ridge`)."""
        from langslice.engines.stackfit import losses

        block = self.method.contrast_block
        if block is None:
            return losses.intensity_matched(read, fixed, weight, ridge=_slice_ridge, hold_map=True)
        shape = (fixed.shape[0], fixed.shape[2], fixed.shape[3])
        slots = -(-shape[0] // block[0])
        matched = losses.intensity_matched(
            _blocks(read, block),
            _blocks(fixed, block),
            _blocks(weight, block),
            ridge=lambda gram: _block_ridge(gram, slots),
            hold_map=True,
        )
        return _unblocks(matched, shape, block)

    def reduced(
        self,
        step: int,
        history: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        velocity_step: float,
        affine_step: float,
    ) -> tuple[float, float]:
        """The velocity's and the affine's steps after step *step*: each
        shrunk when its record turned back and forth (module text)."""
        method = self.method
        every = method.reduce_every
        if not every or step <= every or step % every:
            return velocity_step, affine_step
        recent = history[-NUMBERS.turn_history :]

        def turned(part: int) -> bool:
            signs = [np.sign(recent[k + 1][part] - recent[k][part]) for k in range(3)]
            return bool(np.any((signs[2] != signs[1]) & (signs[1] != signs[0])))

        if turned(0):
            velocity_step *= method.reduce_factor
        if turned(1) or turned(2):
            affine_step *= method.reduce_factor
        return velocity_step, affine_step

    def update(
        self,
        level: _Level,
        step: int,
        velocity_step: float,
        affine_step: float,
        affine: Any,
        slices: Any,
        undone: Any,
    ) -> None:
        """One step of every parameter from this step's gradients (module text)."""
        import torch

        method = self.method
        whitened = self.velocity.whitened_velocity
        assert whitened.grad is not None and affine.grad is not None and slices.grad is not None
        axes = (-3, -2, -1)
        size = tuple(whitened.shape[-3:])
        smoothed = torch.fft.irfftn(
            torch.fft.rfftn(whitened.grad, dim=axes) * level.narrow, s=size, dim=axes
        )
        if step >= method.warp_start:
            whitened -= velocity_step * smoothed
        whitened.grad = None
        double = torch.float64
        raised = torch.linalg.solve(
            level.affine_metric.to(double), affine.grad[:3, :4].reshape(-1).to(double)
        )
        held_row = self.affine[0].clone()
        self.affine[:3] -= affine_step * raised.reshape(3, 4).to(self.dtype)
        if method.lock_slice_axis:
            self.affine[0] = held_row
        if not method.out_of_plane:
            normal = self.affine[0, :3] / self.affine[0, :3].norm()
            projection = torch.eye(3, dtype=self.dtype, device=self.device) - torch.outer(
                normal, normal
            )
            turned = projection.flip(0).flip(1)
            whitened.copy_(torch.einsum("ij,fsj...->fsi...", turned, whitened))
        moved = torch.linalg.solve(
            level.slice_metric.to(double),
            slices.grad[:, :2, :3].reshape(-1, 6, 1).to(double),
        ).reshape(-1, 2, 3)
        if step > method.slice_start:
            self.slices[:, :2, :3] -= method.slice_learning_rate * moved.to(self.dtype)
        left, _, right = torch.linalg.svd(self.slices[:, :2, :2])
        self.slices[:, :2, :2] = left @ right
        self.slices[:, :2, 2] += undone.detach()[:, :2, :2] @ self.affine[1:3, 3]
        self.affine[1:3, 3] = 0.0
        if method.up_vector is not None:
            up = self.affine[:3, :3] @ self.tensor(method.up_vector)
            angle = torch.atan2(up[1], up[2]) + math.pi / 2.0
            cos, sin = torch.cos(angle), torch.sin(angle)
            turn = torch.eye(4, dtype=self.dtype, device=self.device)
            turn[1, 1], turn[1, 2], turn[2, 1], turn[2, 2] = cos, -sin, sin, cos
            self.affine.copy_(turn @ self.affine)
            self.slices.copy_(self.slices @ torch.linalg.inv(turn)[1:, 1:])


def _slice_ridge(gram: Any) -> Any:
    """emlddmm's ridge of each slice's contrast system ``(S, k, k)``: its
    largest entry plus one, times :data:`NUMBERS`' ``contrast_ridge``."""
    return (gram.amax(dim=(1, 2), keepdim=True) + 1.0) * NUMBERS.contrast_ridge


def _block_ridge(gram: Any, slots: int) -> Any:
    """emlddmm's ridge of each block's contrast system ``(blocks, k, k)``,
    the blocks of *slots* slice blocks in turn: each diagonal entry's largest
    value over the slice block's blocks, plus one, times :data:`NUMBERS`'
    ``contrast_ridge``."""
    size = gram.shape[-1]
    per_slice = gram.reshape(slots, -1, size, size).amax(dim=1, keepdim=True)
    ridge = (per_slice + 1.0) * NUMBERS.contrast_ridge
    return ridge.expand(slots, gram.shape[0] // slots, size, size).reshape(-1, size, size)


def _blocks(values: Any, block: tuple[int, int, int]) -> Any:
    """``(S, K, R, Cc)`` as ``(blocks, K, b0 b1, b2)``, padded with zeros at
    the far ends to whole blocks."""
    import torch.nn.functional as F

    slots, count, rows, cols = values.shape
    pad = [(-n) % b for n, b in zip((slots, rows, cols), block, strict=True)]
    held = F.pad(values, (0, pad[2], 0, pad[1], 0, 0, 0, pad[0]))
    b0, b1, b2 = block
    shaped = held.reshape(
        held.shape[0] // b0, b0, count, held.shape[2] // b1, b1, held.shape[3] // b2, b2
    )
    return shaped.permute(0, 3, 5, 2, 1, 4, 6).reshape(-1, count, b0 * b1, b2)


def _unblocks(values: Any, shape: tuple[int, int, int], block: tuple[int, int, int]) -> Any:
    """:func:`_blocks` undone: ``(S, C, R, Cc)`` of *shape* ``(S, R, Cc)``."""
    b0, b1, b2 = block
    padded = [n + (-n) % b for n, b in zip(shape, block, strict=True)]
    count = values.shape[1]
    shaped = values.reshape(
        padded[0] // b0, padded[1] // b1, padded[2] // b2, count, b0, b1, b2
    ).permute(0, 4, 3, 1, 5, 2, 6)
    whole = shaped.reshape(padded[0], count, padded[1], padded[2])
    return whole[: shape[0], :, : shape[1], : shape[2]]
