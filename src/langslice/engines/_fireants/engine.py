"""FireANTs SyN or Greedy behind a plain call: arrays in, displacement fields out.

The engine sees a fixed image (the section), a moving image (the placed
atlas, already on the section's working grid), a fixed and a moving mask, and
the physical spacing and origin of that grid. :func:`run_engine` (on the GPU
when there is one, in the engine service) returns a displacement field in
millimetres on the working grid that points from a section point to the
matching point of the placed atlas image (the convention of
brainglobe-registration and of ANTs' resampling fields:
``atlas_point = section_point + field(section_point)``), and its inverse.

Determinism: identical inputs give identical results. FireANTs runs with
torch's deterministic algorithms (:func:`_deterministic`); on the CPU torch
runs on :data:`~langslice.engines._shared.stain.FIT_THREADS` threads, because
a multithreaded sum's last bits depend on how the work is split.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import inspect
import io
import logging
import os
import sys
import threading
import time
import types
import warnings
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from langslice.core.fits.deformable.building import (
    EngineInputs,
    EngineResult,
)
from langslice.core.fits.deformable.inversion import invert_normalized
from langslice.core.fits.deformable.settings import (
    DETAIL,
    TOTAL_SIGMA_FRACTION,
    FitSettings,
    Metric,
)
from langslice.engines._shared.affine import AffineResult
from langslice.engines._shared.stain import (
    FIT_THREADS,
    MUTUAL_INFORMATION_BINS,
    RANDOM_SEED,
)
from langslice.runtime import executor
from langslice.runtime.slots import gpu_turn, on_gpu, retried_on_oom

logger = logging.getLogger(__name__)

FIREANTS_LEARNING_RATE = 0.8
MASKED_LOSS = "masked_custom"
FIREANTS_SHRINK = 2
FIREANTS_VERSION = importlib.metadata.version("fireants")
_CUBLAS_ENV = ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def run_engine(
    inputs: EngineInputs, settings: FitSettings, options: dict[str, Any] | None = None
) -> EngineResult:
    """Fit one deformation with FireANTs' SyN, *options* set over the
    registration's arguments. A ``loss_type`` of FireANTs' own in *options*
    compares the images with the masks' excluded pixels set to zero on both
    sides, since only LangSlice's loss reads the mask as a channel. Raises
    when FireANTs is not installed or fails, and for any other engine
    (Elastix fits affines only)."""
    if settings.engine != "fireants":
        raise ValueError(
            f"No deformable fit with {settings.engine!r}: the deformable engine is SyN (FireANTs)"
        )
    return executor.run(
        _run_fireants,
        inputs,
        settings,
        settings.metric,
        dict(options or {}),
        cost=executor.Cost(cpu=0),
    )


_TORCH_LOCK = threading.Lock()


def _no_lock(*_args: object) -> None:
    """Take no lock: what the stand-in ``fcntl`` gives for ``flock``."""


@contextlib.contextmanager
def _windows_fcntl() -> Iterator[None]:
    """On Windows, a stand-in ``fcntl`` for the length of FireANTs' import:
    FireANTs (1.5.0) imports the Unix-only module at the top of
    ``fireants.io.image`` for a file lock only its multi-GPU training takes,
    which LangSlice never runs. Removed afterwards, so no other library takes
    the stand-in for a working lock."""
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


_IMPORTING = threading.Lock()


def import_fireants() -> Any:
    """Import torch and FireANTs' registrations (``RuntimeError`` with the install hint).

    Sets ``CUBLAS_WORKSPACE_CONFIG`` first when nothing set it, so the
    deterministic algorithms can run on the GPU.
    """
    os.environ.setdefault(*_CUBLAS_ENV)
    _IMPORTING.acquire()
    try:
        import torch

        for name in (
            "fireants",
            "fireants.registration.optimizers.adam",
            "fireants.interpolator",
            "fireants.registration.abstract",
            "fireants.io.image",
        ):
            logging.getLogger(name).setLevel(logging.ERROR)
        with contextlib.redirect_stdout(io.StringIO()), _windows_fcntl():
            for module in ("syn", "greedy", "affine"):
                importlib.import_module(f"fireants.registration.{module}")
    except ImportError as exc:
        raise RuntimeError(
            "The deformable engine needs FireANTs and torch, LangSlice dependencies "
            "(reinstall LangSlice)"
        ) from exc
    finally:
        _IMPORTING.release()
    return torch


def fit_device() -> str:
    """``cuda`` when torch sees a GPU, else ``cpu``."""
    torch = import_fireants()
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class _TorchSettings:
    """Count this process's running fits; keep torch's settings from before.

    :func:`_deterministic` puts them back after the last fit.
    """

    running: int = 0
    saved: tuple[bool, bool, bool, int] = (False, True, False, 1)


_TORCH_SETTINGS = _TorchSettings()


@contextlib.contextmanager
def _deterministic(device: str) -> Generator[None, None, None]:
    """Hold torch's deterministic settings while any fit of this process runs.

    Several fits run at once on threads: the first sets the deterministic
    algorithms, the seed and (CPU) thread count, the last puts the process's
    own back. No fit draws a random number, so the fits beside it never
    change its result.
    """
    import torch

    settings = _TORCH_SETTINGS
    with _TORCH_LOCK:
        if settings.running == 0:
            settings.saved = (
                torch.are_deterministic_algorithms_enabled(),
                torch.backends.cudnn.enabled,
                torch.backends.cudnn.benchmark,
                torch.get_num_threads(),
            )
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False
            if device == "cpu":
                torch.set_num_threads(FIT_THREADS)
            torch.manual_seed(RANDOM_SEED)
        settings.running += 1
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*does not have a deterministic")
            yield
    finally:
        with _TORCH_LOCK:
            settings.running -= 1
            if settings.running == 0:
                enabled, cudnn, benchmark, threads = settings.saved
                torch.use_deterministic_algorithms(enabled)
                torch.backends.cudnn.enabled = cudnn
                torch.backends.cudnn.benchmark = benchmark
                torch.set_num_threads(threads)


@contextlib.contextmanager
def _own_stream(device: str) -> Generator[None, None, None]:
    """Run a GPU fit on a CUDA stream of its own.

    Fits on several threads then overlap on the GPU; on the shared default
    stream they would queue behind each other.
    """
    if not on_gpu(device):
        yield
        return
    import torch

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        yield
    stream.synchronize()


def _channel_loss(
    torch: Any,
    terms: list[tuple[str, float]],
    kernel_px: int,
) -> Any:
    """ANTs' multivariate metric on FireANTs' images: one metric per channel
    (``terms``: metric name and weight, in channel order), weights normalized,
    every term measured under one mask, the last channel of both images
    (fixed x warped moving). FireANTs' own losses apply one metric to every
    channel, and its masked local correlation sums each window over masked pixels
    too, so a blanked excluded region still pulled the tissue around it; here,
    as in ITK's neighbourhood correlation, a window counts only the pixels
    inside the mask."""
    from fireants.losses.cc import separable_filtering
    from fireants.losses.mi import GlobalMutualInformationLoss

    information = GlobalMutualInformationLoss(num_bins=MUTUAL_INFORMATION_BINS, masked=True)
    total_weight = float(sum(weight for _metric, weight in terms))

    def box(x: Any) -> Any:
        ones = torch.ones(kernel_px, dtype=x.dtype, device=x.device)
        return separable_filtering(x, [ones, ones])

    def correlation(p: Any, t: Any, mask: Any) -> Any:
        n = box(mask)
        valid = n > 0.5 * kernel_px
        n = n.clamp(min=1.0)
        sp, st = box(mask * p), box(mask * t)
        cross = box(mask * p * t) - sp * st / n
        var_p = (box(mask * p * p) - sp * sp / n).clamp(min=1e-5)
        var_t = (box(mask * t * t) - st * st / n).clamp(min=1e-5)
        ncc = (cross * cross + 1e-5) / (var_p * var_t + 1e-5)
        return -(ncc.clamp(max=1.0) * mask * valid).sum() / ((mask * valid).sum() + 1e-8)

    class ChannelLoss(torch.nn.Module):
        def forward(self, pred: Any, target: Any) -> Any:
            mask = (pred[:, -1:] * target[:, -1:]).detach()
            area = mask.sum() + 1e-8
            loss = pred.new_zeros(())
            for k, (metric, weight) in enumerate(terms):
                p, t = pred[:, k : k + 1], target[:, k : k + 1]
                if metric == "local_correlation":
                    value = correlation(p, t, mask)
                elif metric == "mean_squares":
                    value = ((p - t) ** 2 * mask).sum() / area
                else:
                    value = information(
                        torch.cat([p, mask], 1), torch.cat([t, torch.ones_like(mask)], 1)
                    )
                loss = loss + (weight / total_weight) * value
            return loss

    return ChannelLoss()


def _global_step_sgd() -> type:
    from fireants.registration.optimizers.sgd import WarpSGD

    class GlobalStepSGD(WarpSGD):
        """ANTs' gradient step: the gradient scaled so its largest vector is one,
        so FireANTs' SGD (one composition per step, ``compose_n`` 1) moves that
        pixel lr half-resolutions and every other pixel in proportion."""

        def step(self, loss: Any = None) -> None:
            grad = self.warp.grad
            grad.data.div_(grad.data.norm(p=2, dim=-1).max() + 1e-12)
            super().step(loss)

    return GlobalStepSGD


def _sgd_options() -> dict[str, int]:
    """Return FireANTs' SGD options for one composition per step.

    FireANTs 1.5.0's SGD composes each step once and takes no
    ``compose_n``; a newer FireANTs takes ``compose_n`` and composes ten
    times by default.
    """
    if "compose_n" in inspect.signature(_global_step_sgd()).parameters:
        return {"compose_n": 1}
    return {}


def _invert(displacement: Any) -> Any:
    """v with v(x) = -u(x + v(x)) for a (1, H, W, 2) normalized displacement u,
    by sampling only (:func:`~langslice.core.fits.deformable.inversion.invert_normalized`).
    FireANTs' own inversion (``compositive_warp_inverse``) is an optimization
    whose gradient scatters into the field it samples, which differs run to run
    on the GPU."""
    height, width = displacement.shape[1:3]
    return invert_normalized(displacement, -displacement, (width, height))


def _channels(
    inputs: EngineInputs, metric: str
) -> tuple[bool, list[tuple[str, float]], list[np.ndarray], list[np.ndarray]]:
    """Whether the edge channel is in, the loss terms and both images'
    channels: the first pair, the edges, then the caller's channels, each
    with its own weight and metric (the fit's where it names none)."""
    edges = inputs.fixed_edges is not None and inputs.moving_edges is not None
    terms: list[tuple[str, float]] = [(metric, 1.0)]
    fixed_channels = [inputs.fixed]
    moving_channels = [inputs.moving]
    if inputs.fixed_edges is not None and inputs.moving_edges is not None:
        terms.append((metric, float(inputs.edge_weight)))
        fixed_channels.append(inputs.fixed_edges)
        moving_channels.append(inputs.moving_edges)
    for channel in inputs.channels:
        terms.append((channel.metric or metric, float(channel.weight)))
        fixed_channels.append(channel.fixed)
        moving_channels.append(channel.moving)
    return edges, terms, fixed_channels, moving_channels


def _batched(
    torch: Any,
    inputs: EngineInputs,
    channels: list[np.ndarray],
    mask: np.ndarray,
    device: str,
    *,
    mask_channel: bool = True,
) -> Any:
    """The channels and the mask (the last channel) as FireANTs' images on
    the working grid; without *mask_channel* (a loss of FireANTs' own, which
    compares every channel), the channels zero where the mask excludes."""
    import SimpleITK as sitk
    from fireants.io.image import BatchedImages, Image

    kept = mask.astype(np.float32)
    layers = [*channels, kept] if mask_channel else [channel * kept for channel in channels]
    stack = np.stack(layers, axis=-1).astype(np.float64)
    itk = sitk.GetImageFromArray(stack, isVector=True)
    itk.SetSpacing([float(v) for v in inputs.spacing_mm])
    itk.SetOrigin([float(v) for v in inputs.origin_mm])
    return BatchedImages([Image(itk, device=device, dtype=torch.float32)])


def run_affine(inputs: EngineInputs, metric: Metric) -> AffineResult:
    """Fit one affine with FireANTs' ``AffineRegistration``, in the engine service."""
    return executor.run(_run_affine, inputs, metric, cost=executor.Cost(cpu=0))


@dataclass(frozen=True)
class AffineSchedule:
    """FireANTs' affine as its own examples run it: Adam at FireANTs' default
    step, rotation and scaling about the image centre, each scale's steps.

    Parameters
    ----------
    scales
        The downsampling of each level, coarse to fine.
    iterations
        The steps at each level.
    learning_rate
        Adam's step (``AffineRegistration``'s default).
    """

    scales: tuple[int, ...] = (4, 2, 1)
    iterations: tuple[int, ...] = (200, 100, 50)
    learning_rate: float = 3e-2


AFFINE = AffineSchedule()


def _run_affine(inputs: EngineInputs, metric: Metric) -> AffineResult:
    torch = import_fireants()
    from fireants.registration.affine import AffineRegistration

    if metric not in ("local_correlation", "mutual_information", "mean_squares"):
        raise ValueError(f"FireANTs has no {metric!r} metric here")
    start = time.perf_counter()
    device = fit_device()
    radius = max(1, int(inputs.correlation_radius_px))
    edges, terms, fixed_channels, moving_channels = _channels(inputs, metric)

    def fit_once() -> np.ndarray:
        with gpu_turn(device), _deterministic(device), _own_stream(device):
            fixed = _batched(torch, inputs, fixed_channels, inputs.fixed_mask, device)
            moving = _batched(torch, inputs, moving_channels, inputs.moving_mask, device)
            registration: Any = AffineRegistration(
                scales=list(AFFINE.scales),
                iterations=list(AFFINE.iterations),
                fixed_images=fixed,
                moving_images=moving,
                loss_type=MASKED_LOSS,
                custom_loss=_channel_loss(torch, terms, 2 * radius + 1),
                optimizer="Adam",
                optimizer_lr=AFFINE.learning_rate,
                progress_bar=False,
                dtype=torch.float32,
            )
            registration.optimize()
            with torch.no_grad():
                matrix = registration.get_affine_matrix()[0].detach().cpu().double().numpy()
            del registration, fixed, moving
            if device == "cuda":
                torch.cuda.empty_cache()
            return matrix

    matrix, _retries = retried_on_oom(device == "cuda", fit_once)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:2, :2])) < 1e-6:
        raise RuntimeError("FireANTs returned a non-finite or singular affine")
    return AffineResult(
        matrix_mm=matrix,
        native_parameters={
            "AffineRegistration": {
                "metric": metric,
                "loss_terms": [list(t) for t in terms],
                "scales": list(AFFINE.scales),
                "iterations": list(AFFINE.iterations),
                "optimizer": "Adam",
                "optimizer_lr": AFFINE.learning_rate,
                "around_center": True,
                "edge_channel": edges,
                "device": device,
                "random_seed": RANDOM_SEED,
                "deterministic": True,
            }
        },
        runtime_s=time.perf_counter() - start,
        engine_version=f"fireants {FIREANTS_VERSION} (torch {torch.__version__}, {device})",
    )


def _run_fireants(
    inputs: EngineInputs,
    settings: FitSettings,
    metric: Metric,
    overrides: dict[str, Any] | None = None,
) -> EngineResult:
    torch = import_fireants()
    from fireants.registration.greedy import GreedyRegistration
    from fireants.registration.syn import SyNRegistration
    from fireants.utils.util import compose_warp

    if metric not in ("local_correlation", "mutual_information", "mean_squares"):
        raise ValueError(f"FireANTs has no {metric!r} metric here")
    start = time.perf_counter()
    device = fit_device()
    level = DETAIL[settings.detail]
    greedy = settings.method == "greedy"
    voxel_mm = float(np.mean(inputs.spacing_mm))
    learning_rate = FIREANTS_LEARNING_RATE
    scale = float(inputs.brain_scale)
    update_sigma_mm = settings.smoothness_um / 1000.0 * scale
    total_sigma_mm = update_sigma_mm * TOTAL_SIGMA_FRACTION
    grad_sigma = update_sigma_mm / voxel_mm
    warp_sigma = total_sigma_mm / voxel_mm
    radius = max(1, int(inputs.correlation_radius_px))
    edges, terms, fixed_channels, moving_channels = _channels(inputs, metric)
    own_loss = (overrides or {}).get("loss_type", MASKED_LOSS) == MASKED_LOSS

    levels = len(level.iterations)
    scales = [FIREANTS_SHRINK**k for k in range(levels - 1, -1, -1)]
    height, width = inputs.fixed.shape
    waited: list[float] = []

    def fit_once() -> tuple[np.ndarray, np.ndarray]:
        with (
            gpu_turn(device) as turn,
            _deterministic(device),
            _own_stream(device),
        ):
            waited.append(turn.waited_s)
            fixed = _batched(
                torch, inputs, fixed_channels, inputs.fixed_mask, device, mask_channel=own_loss
            )
            moving = _batched(
                torch, inputs, moving_channels, inputs.moving_mask, device, mask_channel=own_loss
            )
            kind: Any = GreedyRegistration if greedy else SyNRegistration
            arguments: dict[str, Any] = {
                "scales": scales,
                "iterations": list(level.iterations),
                "loss_type": MASKED_LOSS,
                "custom_loss": _channel_loss(torch, terms, 2 * radius + 1),
                "optimizer": "SGD",
                "optimizer_lr": learning_rate,
                "optimizer_params": _sgd_options(),
                "smooth_grad_sigma": grad_sigma,
                "smooth_warp_sigma": warp_sigma,
                "progress_bar": False,
                "dtype": torch.float32,
                **(overrides or {}),
            }
            registration: Any = kind(fixed_images=fixed, moving_images=moving, **arguments)
            halves = (
                (registration.warp,) if greedy else (registration.fwd_warp, registration.rev_warp)
            )
            if arguments["optimizer"] == "SGD":
                for half in halves:
                    half.optimizer.__class__ = _global_step_sgd()
            registration.optimize()
            with torch.no_grad():
                if greedy:
                    forward = registration.warp.get_warp().detach()
                    inverse = _invert(forward)
                else:
                    forward_warp = registration.fwd_warp.get_warp().detach()
                    reverse_warp = registration.rev_warp.get_warp().detach()
                    forward = compose_warp(forward_warp, _invert(reverse_warp))
                    inverse = compose_warp(reverse_warp, _invert(forward_warp))
            to_mm = np.array(
                [
                    (width - 1) / 2.0 * inputs.spacing_mm[0],
                    (height - 1) / 2.0 * inputs.spacing_mm[1],
                ],
                dtype=np.float64,
            )
            forward_mm = forward[0].detach().cpu().double().numpy() * to_mm
            inverse_mm = inverse[0].detach().cpu().double().numpy() * to_mm
            del registration, fixed, moving
            if device == "cuda":
                torch.cuda.empty_cache()
            return forward_mm, inverse_mm

    (forward_mm, inverse_mm), retries = retried_on_oom(device == "cuda", fit_once)
    waited_s = sum(waited)
    options: dict[str, Any] = {
        "metric": metric,
        "loss_terms": [list(t) for t in terms],
        "scales": scales,
        "iterations": list(level.iterations),
        "optimizer": "SGD, ANTs' step rule",
        "optimizer_lr": learning_rate,
        "smooth_grad_sigma_px": grad_sigma,
        "smooth_warp_sigma_px": warp_sigma,
        "update_sigma_mm": update_sigma_mm,
        "total_sigma_mm": total_sigma_mm,
        "brain_scale": scale,
        "edge_channel": edges,
        "edge_weight": float(inputs.edge_weight) if edges else 0.0,
        "device": device,
        "random_seed": RANDOM_SEED,
        "deterministic": True,
        "overrides": {key: repr(value) for key, value in (overrides or {}).items()},
    }
    if metric == "local_correlation":
        options["cc_kernel_px"] = 2 * radius + 1
        options["correlation_radius_mm"] = radius * voxel_mm
    if device == "cpu":
        options["threads"] = FIT_THREADS
    return EngineResult(
        field_mm=np.ascontiguousarray(forward_mm, dtype=np.float32),
        inverse_field_mm=np.ascontiguousarray(inverse_mm, dtype=np.float32),
        inverse_source="engine",
        native_parameters={"GreedyRegistration" if greedy else "SyNRegistration": options},
        runtime_s=time.perf_counter() - start,
        engine_version=f"fireants {FIREANTS_VERSION} (torch {torch.__version__}, {device})",
        gpu_wait_s=waited_s,
        oom_retries=retries,
    )
