"""FireANTs' SyN as a registration method."""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.metadata
import io
import logging
import os
import sys
import threading
import types
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.inversion import invert_normalized
from langslice.core.geometry.registration import (
    FIT,
    FixedGrid,
    Landmarks,
    Metric,
    RegistrationResult,
    after_initial,
    on_fixed_grid,
    per_channel,
)
from langslice.core.geometry.transforms import DisplacementField, Transform
from langslice.engines.registration import AUTO, parallel_fits, resolve_device
from langslice.runtime import executor
from langslice.runtime.slots import gpu_turn, on_gpu, release_cached_gpu_memory, retried_on_oom

if TYPE_CHECKING:
    import torch
    from fireants.io.image import BatchedImages

MASKED_LOSS = "masked_custom"
TOTAL_SIGMA_FRACTION = 0.25
"""The whole warp's smoothing as a share of the update's (``smoothness_um``)."""
FIREANTS_VERSION = importlib.metadata.version("fireants")
QUIET = ("registration.optimizers.adam", "interpolator", "registration.abstract", "io.image")
"""FireANTs' modules (after ``fireants`` itself) whose loggers are held at errors."""

_IMPORTING = threading.Lock()
_TORCH_LOCK = threading.Lock()


def _no_lock(*_args: object) -> None:
    """Take no lock: the stand-in ``fcntl``'s ``flock``."""


@contextlib.contextmanager
def _windows_fcntl() -> Generator[None, None, None]:
    """On Windows, a stand-in ``fcntl`` (no locks) while FireANTs imports the Unix module."""
    if sys.platform != "win32" or "fcntl" in sys.modules:
        yield
        return
    stand_in = types.ModuleType("fcntl")
    vars(stand_in).update(LOCK_EX=2, LOCK_UN=8, flock=_no_lock)
    sys.modules["fcntl"] = stand_in
    try:
        yield
    finally:
        del sys.modules["fcntl"]


def import_fireants() -> None:
    """Import torch and FireANTs' SyN quietly; ``RuntimeError`` with the install hint."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with _IMPORTING:
        try:
            importlib.import_module("torch")
            for name in ("fireants", *(f"fireants.{one}" for one in QUIET)):
                logging.getLogger(name).setLevel(logging.ERROR)
            with contextlib.redirect_stdout(io.StringIO()), _windows_fcntl():
                importlib.import_module("fireants.registration.syn")
        except ImportError as exc:
            hint = "The deformable engine needs FireANTs and torch (reinstall LangSlice)"
            raise RuntimeError(hint) from exc


_RUNNING: list[tuple[bool, bool, bool, int]] = []
"""One entry a running fit of this process: torch's settings from before the first."""


@contextlib.contextmanager
def _deterministic(device: str) -> Generator[None, None, None]:
    """Hold torch's deterministic settings, seeded, while any fit of this process runs."""
    import torch

    with _TORCH_LOCK:
        if not _RUNNING:
            _RUNNING.append(
                (
                    torch.are_deterministic_algorithms_enabled(),
                    torch.backends.cudnn.enabled,
                    torch.backends.cudnn.benchmark,
                    torch.get_num_threads(),
                )
            )
            torch.use_deterministic_algorithms(mode=True, warn_only=True)
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False
            if device == "cpu":
                torch.set_num_threads(FIT.threads)
            torch.manual_seed(FIT.random_seed)
        else:
            _RUNNING.append(_RUNNING[0])
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*does not have a deterministic")
            yield
    finally:
        with _TORCH_LOCK:
            enabled, cudnn, benchmark, threads = _RUNNING.pop()
            if not _RUNNING:
                torch.use_deterministic_algorithms(enabled)
                torch.backends.cudnn.enabled = cudnn
                torch.backends.cudnn.benchmark = benchmark
                torch.set_num_threads(threads)


@contextlib.contextmanager
def _own_stream(device: str) -> Generator[None, None, None]:
    """Run a GPU fit on a CUDA stream of its own."""
    import torch

    if not on_gpu(device):
        yield
        return
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        yield
    stream.synchronize()


def _global_step_sgd() -> type:
    from fireants.registration.optimizers.sgd import WarpSGD

    class GlobalStepSGD(WarpSGD):
        """ANTs' gradient step: the gradient scaled so its largest vector is one."""

        warp: torch.Tensor

        def step(self, loss: torch.Tensor | None = None) -> None:
            grad: Any = self.warp.grad
            grad.data.div_(grad.data.norm(p=2, dim=-1).max() + 1e-12)
            super().step(loss)

    return GlobalStepSGD


def _invert(displacement: torch.Tensor) -> torch.Tensor:
    """v with v(x) = -u(x + v(x)) for a normalized displacement u, by sampling only."""
    height, width = displacement.shape[1:3]
    return invert_normalized(displacement, -displacement, (width, height))


OwnLoss = Callable[["torch.Tensor", "torch.Tensor", "torch.Tensor"], "torch.Tensor"]
"""A loss of the caller's: ``loss(moved, fixed, mask)`` on the images' channels ``(1, C, H, W)``
and the compared pixels ``(1, 1, H, W)``, both images warped to SyN's midpoint, returning a
scalar tensor that is added to the fit's loss."""

LANDMARK_CHANNELS = 3
"""The channels landmarks add before the mask: the target x and y in millimetres on the fixed
side (the moving side's own coordinates), and the landmark weights."""
LANDMARK_EPSILON_MM2 = 1e-6
"""Added under the square root of a landmark distance, so its gradient stays finite at 0."""


def _channel_loss(
    terms: Sequence[tuple[Metric, float]],
    kernel_px: int,
    *,
    landmarks: bool = False,
    extra: OwnLoss | None = None,
) -> torch.nn.Module:
    """ANTs' multivariate metric: one metric and weight per channel, every term under one mask
    (the last channel); a local-correlation window counts only mask pixels, and mutual
    information scales each image to 0..1 by its own range over the compared pixels. With
    *landmarks*, the three channels before the mask add the weighted landmark distance (in the
    weights' proportion to the metrics', as Elastix's metric weights stand); *extra* is added
    as it is."""
    import torch
    from fireants.losses.cc import separable_filtering
    from fireants.losses.mi import GlobalMutualInformationLoss

    information = GlobalMutualInformationLoss(num_bins=FIT.mutual_information_bins, masked=True)
    total_weight = float(sum(weight for _metric, weight in terms))

    def box(x: torch.Tensor) -> torch.Tensor:
        ones = torch.ones(kernel_px, dtype=x.dtype, device=x.device)
        return separable_filtering(x, [ones, ones])

    def own_range(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        inside = x.detach()[mask >= 0.5]
        if inside.numel() == 0:
            return x
        low, high = inside.min(), inside.max()
        return (x - low) / (high - low).clamp(min=1e-12)

    def mutual_information(p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return information(
            torch.cat([own_range(p, mask), mask], 1),
            torch.cat([own_range(t, mask), torch.ones_like(mask)], 1),
        )

    def local_correlation(p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n = box(mask)
        valid = n > 0.5 * kernel_px
        n = n.clamp(min=1.0)
        sp, st = box(mask * p), box(mask * t)
        cross = box(mask * p * t) - sp * st / n
        var_p = (box(mask * p * p) - sp * sp / n).clamp(min=1e-5)
        var_t = (box(mask * t * t) - st * st / n).clamp(min=1e-5)
        ncc = (cross * cross + 1e-5) / (var_p * var_t + 1e-5)
        return -(ncc.clamp(max=1.0) * mask * valid).sum() / ((mask * valid).sum() + 1e-8)

    def mean_squares(p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return ((p - t) ** 2 * mask).sum() / (mask.sum() + 1e-8)

    term: dict[Metric, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "mutual_information": mutual_information,
        "local_correlation": local_correlation,
        "mean_squares": mean_squares,
    }

    count = len(terms)
    scale = 1.0 / total_weight if total_weight > 0 else 1.0

    def landmark_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        moved = pred[:, count : count + 2]
        aimed = target[:, count : count + 2]
        weight = target[:, count + 2 : count + 3]
        apart = ((moved - aimed) ** 2).sum(1, keepdim=True) + LANDMARK_EPSILON_MM2
        return (weight * apart.sqrt()).sum()

    class ChannelLoss(torch.nn.Module):
        def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            mask = (pred[:, -1:] * target[:, -1:]).detach()
            loss = pred.new_zeros(())
            for k, (metric, weight) in enumerate(terms):
                value = term[metric](pred[:, k : k + 1], target[:, k : k + 1], mask)
                loss += (weight * scale) * value
            if landmarks:
                loss += scale * landmark_distance(pred, target)
            if extra is not None:
                loss += extra(pred[:, :count], target[:, :count], mask)
            return loss

    return ChannelLoss()


def _coordinates(grid: FixedGrid) -> tuple[np.ndarray, np.ndarray]:
    """Every fixed grid pixel's physical x and y, ``(H, W)`` each."""
    height, width = grid.fixed.shape[:2]
    x = grid.origin[0] + grid.spacing[0] * np.arange(width, dtype=np.float64)
    y = grid.origin[1] + grid.spacing[1] * np.arange(height, dtype=np.float64)
    return np.broadcast_to(x[None, :], (height, width)), np.broadcast_to(
        y[:, None], (height, width)
    )


def landmark_channels(
    grid: FixedGrid, landmarks: Landmarks, radius_um: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The fixed and moving sides' landmark channels (:data:`LANDMARK_CHANNELS`). Each fixed
    pixel within *radius_um* of a landmark's fixed point (the nearest one's) aims at the moving
    point shifted as far as the pixel is from the fixed point, so the window around each landmark
    is pulled over as one; its weight is a Gaussian (sigma half the radius) summing to the
    landmark's weight over N. A landmark whose window holds no pixel keeps its nearest one. The
    moving side holds its own coordinates."""
    x, y = _coordinates(grid)
    radius_mm = radius_um / 1000.0
    apart = np.stack([np.hypot(x - px, y - py) for px, py in landmarks.fixed_points])
    nearest = np.argmin(apart, axis=0)
    inside = np.take_along_axis(apart, nearest[None], 0)[0] <= radius_mm
    aim_x, aim_y = np.array(x), np.array(y)
    weight = np.zeros(x.shape, dtype=np.float64)
    count = len(landmarks.weights)
    for k in range(count):
        window = inside & (nearest == k)
        if not window.any():
            window = np.zeros(x.shape, dtype=bool)
            window[np.unravel_index(np.argmin(apart[k]), x.shape)] = True
        shift = landmarks.moving_points[k] - landmarks.fixed_points[k]
        aim_x[window] += shift[0]
        aim_y[window] += shift[1]
        gauss = np.exp(-0.5 * (apart[k][window] / max(radius_mm / 2.0, 1e-12)) ** 2)
        weight[window] = landmarks.weights[k] * gauss / (gauss.sum() * count)
    moving_side = [np.array(x), np.array(y), np.zeros_like(weight)]
    return (
        [one.astype(np.float32) for one in (aim_x, aim_y, weight)],
        [one.astype(np.float32) for one in moving_side],
    )


def _batched(
    grid: FixedGrid,
    images: np.ndarray,
    mask: np.ndarray | None,
    device: str,
    *,
    own: bool,
    extra: Sequence[np.ndarray] = (),
) -> BatchedImages:
    """The channels on FireANTs' grid: for the own loss, *extra* channels and then the mask as
    the last channel; else the mask applied to each."""
    import SimpleITK
    import torch
    from fireants.io.image import BatchedImages
    from fireants.io.image import Image as FireantsImage

    kept = np.ones(images.shape[:2], np.float32) if mask is None else mask.astype(np.float32)
    layers = [images[..., k] for k in range(images.shape[-1])]
    stack = np.stack([*layers, *extra, kept] if own else [layer * kept for layer in layers], -1)
    itk = SimpleITK.GetImageFromArray(stack.astype(np.float64), isVector=True)
    itk.SetSpacing([float(v) for v in grid.spacing])
    itk.SetOrigin([float(v) for v in grid.origin])
    return BatchedImages([FireantsImage(itk, device=device, dtype=torch.float32)])


@dataclass(frozen=True)
class FireantsSyNRegistration:
    """FireANTs' ``SyNRegistration``, a symmetric diffeomorphic deformation: SGD with ANTs' step
    rule at *learning_rate*, *iterations* steps at each level of *scales* (coarse to fine;
    halving per level by default), each update smoothed by *smoothness_um* and the whole warp by
    a quarter of it, *correlation_radius_um* a local correlation's window radius. Landmarks pull
    the tissue within *landmark_radius_um* of each over as one piece (a small window pinches the
    tissue around the point). *loss* is a loss of the caller's added to the fit's
    (:data:`OwnLoss`). *options* sets any argument of FireANTs' registration over these
    (``{"smooth_grad_sigma": 1.0}``; sigmas in grid pixels); landmarks and *loss* need
    LangSlice's own loss, so a ``loss_type`` there refuses them."""

    smoothness_um: float = 80.0
    iterations: tuple[int, ...] = (100, 70, 50, 25)
    scales: tuple[int, ...] | None = None
    learning_rate: float = 0.8
    correlation_radius_um: float = 80.0
    landmark_radius_um: float = 500.0
    loss: OwnLoss | None = field(default=None, hash=False, compare=False)
    options: Mapping[str, object] | None = field(default=None, hash=False)

    @property
    def parallel_fits(self) -> int:
        """Sections fitted together on threads: the GPU's slots, one without a GPU."""
        return parallel_fits()

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Transform | None = None,
        fixed_mask: Image | np.ndarray | None = None,
        moving_mask: Image | np.ndarray | None = None,
        metric: Metric | Sequence[Metric] | None = None,
        weights: Sequence[float] | None = None,
        landmarks: Landmarks | None = None,
    ) -> RegistrationResult:
        """Register *moving* to *fixed* (``RegistrationMethod``); *landmarks* pull the fixed
        points onto the moving ones, weighed as ``Landmarks`` says."""
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
            landmarks=landmarks,
        )
        metrics = per_channel(metric, grid.channels)
        task = functools.partial(_run_warp, self, grid, metrics)
        forward, inverse, version = executor.run(task, cost=executor.Cost(cpu=0))
        step = DisplacementField(grid.field_image(forward), grid.field_image(inverse))
        return RegistrationResult(
            after_initial(initial_transform, step), type(self).__name__, version
        )


def _run_warp(
    method: FireantsSyNRegistration, grid: FixedGrid, metrics: tuple[Metric, ...]
) -> tuple[np.ndarray, np.ndarray, str]:
    """The SyN fit on *grid*: forward and inverse displacements in mm, and the version."""
    import_fireants()
    import torch
    from fireants.registration.syn import SyNRegistration
    from fireants.utils.util import compose_warp

    device = resolve_device(AUTO)
    voxel_mm = float(np.mean(grid.spacing))
    sigma_px = method.smoothness_um / 1000.0 / voxel_mm
    radius_px = max(1, round(method.correlation_radius_um / 1000.0 / voxel_mm))
    overrides = dict(method.options or {})
    own = overrides.get("loss_type", MASKED_LOSS) == MASKED_LOSS
    if not own and (grid.landmarks is not None or method.loss is not None):
        raise ValueError(
            "landmarks and loss= need LangSlice's own loss: leave loss_type out of options"
        )
    fixed_extra: list[np.ndarray] = []
    moving_extra: list[np.ndarray] = []
    if grid.landmarks is not None:
        fixed_extra, moving_extra = landmark_channels(
            grid, grid.landmarks, method.landmark_radius_um
        )
    levels = len(method.iterations)
    scales = method.scales or tuple(2**k for k in range(levels - 1, -1, -1))
    height, width = grid.fixed.shape[:2]
    to_mm = np.array([(width - 1) / 2.0 * grid.spacing[0], (height - 1) / 2.0 * grid.spacing[1]])

    def fit_once() -> tuple[np.ndarray, np.ndarray]:
        with gpu_turn(device), _deterministic(device), _own_stream(device):
            arguments: dict[str, Any] = {
                "scales": list(scales),
                "iterations": list(method.iterations),
                "loss_type": MASKED_LOSS,
                "custom_loss": _channel_loss(
                    list(zip(metrics, grid.weights, strict=True)),
                    2 * radius_px + 1,
                    landmarks=grid.landmarks is not None,
                    extra=method.loss,
                ),
                "optimizer": "SGD",
                "optimizer_lr": method.learning_rate,
                "optimizer_params": {},
                "smooth_grad_sigma": sigma_px,
                "smooth_warp_sigma": sigma_px * TOTAL_SIGMA_FRACTION,
                "progress_bar": False,
                "dtype": torch.float32,
                **overrides,
            }
            registration: Any = SyNRegistration(
                fixed_images=_batched(
                    grid, grid.fixed, grid.fixed_mask, device, own=own, extra=fixed_extra
                ),
                moving_images=_batched(
                    grid, grid.moving, grid.moving_mask, device, own=own, extra=moving_extra
                ),
                **arguments,
            )
            if arguments["optimizer"] == "SGD":
                for half in (registration.fwd_warp, registration.rev_warp):
                    half.optimizer.__class__ = _global_step_sgd()
            registration.optimize()
            with torch.no_grad():
                ahead = registration.fwd_warp.get_warp().detach()
                back = registration.rev_warp.get_warp().detach()
                found = [
                    compose_warp(one, _invert(other))[0]
                    for one, other in ((ahead, back), (back, ahead))
                ]
            answer = [one.detach().cpu().double().numpy() * to_mm for one in found]
            del registration
            if on_gpu(device):
                release_cached_gpu_memory()
            return answer[0], answer[1]

    (forward_mm, inverse_mm), _retries = retried_on_oom(fit_once, gpu=on_gpu(device))
    return (
        np.ascontiguousarray(forward_mm, dtype=np.float32),
        np.ascontiguousarray(inverse_mm, dtype=np.float32),
        f"fireants {FIREANTS_VERSION} (torch {torch.__version__}, {device})",
    )
