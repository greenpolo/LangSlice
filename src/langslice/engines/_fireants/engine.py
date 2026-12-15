"""FireANTs as registration methods: its affine, SyN and Greedy.

:class:`FireantsAffineRegistration`, :class:`FireantsSyNRegistration` and
:class:`FireantsGreedyRegistration` register a moving image to a fixed one
(:mod:`langslice.core.geometry.registration`), each on FireANTs' class of the
same name: the moving image is read onto the fixed grid through the initial
transform, FireANTs fits from the identity there (on the GPU when there is
one, in the engine service), and the result is the initial transform after
FireANTs'. Images are in millimetres (a section's are). A deformation's
field points from a fixed point to the matching point of the moving image
(``moving_point = fixed_point + field(fixed_point)``), its inverse with it.

Every channel is one term of ANTs' multivariate metric, weighed by its
weight, all under one mask (:func:`_channel_loss`). A metric is a name
(``mutual_information``, ``local_correlation``, ``mean_squares``) or a
callable ``metric(warped_moving, fixed, mask)`` of torch tensors
``(1, 1, H, W)`` that returns a loss; a SyN or Greedy regularizer is a
callable ``regularizer(displacement)`` of the warp ``(1, H, W, 2)`` (grid
units) that returns a loss added each step. A method given a callable runs
in this process.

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
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from langslice.core.fits.deformable.inversion import invert_normalized
from langslice.core.fits.deformable.settings import TOTAL_SIGMA_FRACTION
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    FixedGrid,
    Metric,
    RegistrationResult,
    after_initial,
    on_fixed_grid,
    per_channel,
)
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.engines._shared.stain import (
    FIT_THREADS,
    MUTUAL_INFORMATION_BINS,
    RANDOM_SEED,
)
from langslice.runtime import executor
from langslice.runtime.slots import gpu_slots, gpu_turn, on_gpu, retried_on_oom

logger = logging.getLogger(__name__)

METRICS = ("mutual_information", "local_correlation", "mean_squares")
MASKED_LOSS = "masked_custom"
FIREANTS_VERSION = importlib.metadata.version("fireants")
_CUBLAS_ENV = ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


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


def _channel_loss(
    torch: Any,
    terms: Sequence[tuple[Metric, float]],
    kernel_px: int,
    regularizer: Callable[[Any], Any] | None = None,
) -> Any:
    """ANTs' multivariate metric on FireANTs' images: one metric per channel
    (``terms``: metric and weight, in channel order), weights normalized,
    every term measured under one mask, the last channel of both images
    (fixed x warped moving). FireANTs' own losses apply one metric to every
    channel, and its masked local correlation sums each window over masked pixels
    too, so a blanked excluded region still pulled the tissue around it; here,
    as in ITK's neighbourhood correlation, a window counts only the pixels
    inside the mask. Mutual information reads each image of a channel scaled
    to 0..1 by its own minimum and maximum over the compared pixels, as ITK's
    Mattes metric bins each image over its own range: FireANTs' own divides
    both images by their joint maximum, so a section of 0..255 beside an
    atlas image of 0..25666 fell into one bin of 32 and the metric was blind
    to alignment. A callable metric is called as ``metric(p, t, mask)``;
    *regularizer* adds ``regularizer(displacement)`` of each warp in the
    module's ``warps`` (set once the registration exists)."""
    from fireants.losses.cc import separable_filtering
    from fireants.losses.mi import GlobalMutualInformationLoss

    information = GlobalMutualInformationLoss(num_bins=MUTUAL_INFORMATION_BINS, masked=True)
    total_weight = float(sum(weight for _metric, weight in terms))

    def box(x: Any) -> Any:
        ones = torch.ones(kernel_px, dtype=x.dtype, device=x.device)
        return separable_filtering(x, [ones, ones])

    def own_range(x: Any, mask: Any) -> Any:
        """*x* scaled so its compared pixels span 0..1 (the range is held
        fixed for the step, so no gradient runs through it)."""
        inside = x.detach()[mask >= 0.5]
        if inside.numel() == 0:
            return x
        low, high = inside.min(), inside.max()
        return (x - low) / (high - low).clamp(min=1e-12)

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
        warps: tuple[Any, ...] = ()

        def forward(self, pred: Any, target: Any) -> Any:
            mask = (pred[:, -1:] * target[:, -1:]).detach()
            area = mask.sum() + 1e-8
            loss = pred.new_zeros(())
            for k, (metric, weight) in enumerate(terms):
                p, t = pred[:, k : k + 1], target[:, k : k + 1]
                if callable(metric):
                    value = metric(p, t, mask)
                elif metric == "local_correlation":
                    value = correlation(p, t, mask)
                elif metric == "mean_squares":
                    value = ((p - t) ** 2 * mask).sum() / area
                else:
                    value = information(
                        torch.cat([own_range(p, mask), mask], 1),
                        torch.cat([own_range(t, mask), torch.ones_like(mask)], 1),
                    )
                loss = loss + (weight / total_weight) * value
            if regularizer is not None:
                for warp in self.warps:
                    loss = loss + regularizer(warp.get_warp())
            return loss

    return ChannelLoss()


def _metrics(metric: Metric | Sequence[Metric | None] | None, count: int) -> tuple[Metric, ...]:
    """One metric per channel (mutual information by default), each a name of
    :data:`METRICS` or a callable."""
    held = per_channel(metric, count, "mutual_information")
    for one in held:
        if not callable(one) and one not in METRICS:
            raise ValueError(f"a FireANTs metric is one of {list(METRICS)} or a callable")
    return held


def _batched(
    torch: Any,
    grid: FixedGrid,
    images: np.ndarray,
    mask: np.ndarray | None,
    device: str,
    *,
    mask_channel: bool = True,
) -> Any:
    """The channels and the mask (the last channel, every pixel without one)
    as FireANTs' images on the grid; without *mask_channel* (a loss of
    FireANTs' own, which compares every channel), the channels zero where
    the mask excludes."""
    import SimpleITK as sitk
    from fireants.io.image import BatchedImages
    from fireants.io.image import Image as FireantsImage

    kept = np.ones(images.shape[:2], np.float32) if mask is None else mask.astype(np.float32)
    layers = [images[..., k] for k in range(images.shape[-1])]
    stack = np.stack([*layers, kept] if mask_channel else [layer * kept for layer in layers], -1)
    itk = sitk.GetImageFromArray(stack.astype(np.float64), isVector=True)
    itk.SetSpacing([float(v) for v in grid.spacing])
    itk.SetOrigin([float(v) for v in grid.origin])
    return BatchedImages([FireantsImage(itk, device=device, dtype=torch.float32)])


def _kernel_px(radius_um: float, grid: FixedGrid) -> int:
    """The local correlation's window: twice the radius in grid pixels, plus one."""
    radius = max(1, round(radius_um / 1000.0 / float(np.mean(grid.spacing))))
    return 2 * radius + 1


def _called(run: Callable[..., Any], local: bool, *args: Any) -> Any:
    """*run* in the engine service, or here when a callable of the caller's
    rides along (it does not travel to another process)."""
    if local:
        return run(*args)
    return executor.run(run, *args, cost=executor.Cost(cpu=0))


def _parallel_fits() -> int:
    """How many fits a call runs together: as many as the GPU has slots (the
    engine service queues them fairly with other callers' fits), one at a
    time without a GPU."""
    return gpu_slots() if fit_device() == "cuda" else 1


@dataclass(frozen=True)
class FireantsAffineRegistration:
    """FireANTs' ``AffineRegistration`` as its own examples run it: Adam at
    *learning_rate*, rotation and scaling about the image centre,
    *iterations* steps at each of *scales* (downsampling, coarse to fine);
    *correlation_radius_um* is a local correlation's window radius. Takes
    no regularizer."""

    scales: tuple[int, ...] = (4, 2, 1)
    iterations: tuple[int, ...] = (200, 100, 50)
    learning_rate: float = 3e-2
    correlation_radius_um: float = 80.0

    @property
    def parallel_fits(self) -> int:
        """How many sections a call fits together (:func:`_parallel_fits`)."""
        return _parallel_fits()

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Transform | None = None,
        fixed_mask: Image | np.ndarray | None = None,
        moving_mask: Image | np.ndarray | None = None,
        metric: Metric | Sequence[Metric | None] | None = None,
        regularizer: Any = None,
        weights: Sequence[float] | None = None,
    ) -> RegistrationResult:
        """Register *moving* to *fixed*
        (:class:`~langslice.core.geometry.registration.RegistrationMethod`)."""
        if regularizer is not None:
            raise ValueError("FireANTs' affine takes no regularizer")
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
        )
        metrics = _metrics(metric, grid.channels)
        local = any(callable(one) for one in metrics)
        matrix, parameters, runtime_s, version = _called(_run_affine, local, self, grid, metrics)
        return RegistrationResult(
            transform=after_initial(initial_transform, AffineTransform(matrix)),
            method=type(self).__name__,
            version=version,
            runtime_s=runtime_s,
            parameters=parameters,
        )


def _run_affine(
    method: FireantsAffineRegistration, grid: FixedGrid, metrics: tuple[Metric, ...]
) -> tuple[np.ndarray, dict[str, Any], float, str]:
    torch = import_fireants()
    from fireants.registration.affine import AffineRegistration

    start = time.perf_counter()
    device = fit_device()
    terms = list(zip(metrics, grid.weights, strict=True))
    kernel = _kernel_px(method.correlation_radius_um, grid)

    def fit_once() -> np.ndarray:
        with gpu_turn(device), _deterministic(device), _own_stream(device):
            fixed = _batched(torch, grid, grid.fixed, grid.fixed_mask, device)
            moving = _batched(torch, grid, grid.moving, grid.moving_mask, device)
            registration: Any = AffineRegistration(
                scales=list(method.scales),
                iterations=list(method.iterations),
                fixed_images=fixed,
                moving_images=moving,
                loss_type=MASKED_LOSS,
                custom_loss=_channel_loss(torch, terms, kernel),
                optimizer="Adam",
                optimizer_lr=method.learning_rate,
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
    parameters = {
        "AffineRegistration": {
            "loss_terms": [[_named(one), weight] for one, weight in terms],
            "scales": list(method.scales),
            "iterations": list(method.iterations),
            "optimizer": "Adam",
            "optimizer_lr": method.learning_rate,
            "around_center": True,
            "cc_kernel_px": kernel,
            "device": device,
            "random_seed": RANDOM_SEED,
            "deterministic": True,
        }
    }
    version = f"fireants {FIREANTS_VERSION} (torch {torch.__version__}, {device})"
    return matrix, parameters, time.perf_counter() - start, version


def _named(metric: Metric) -> str:
    """A metric as a record keeps it: its name, or the callable's name."""
    return metric if isinstance(metric, str) else str(getattr(metric, "__name__", repr(metric)))


@dataclass(frozen=True)
class _WarpRegistration:
    """FireANTs' SyN or Greedy as LangSlice runs it: SGD with ANTs' step rule
    at *learning_rate*, *iterations* steps at each level of *scales*
    (downsampling, coarse to fine; halving per level by default), each update
    smoothed by *smoothness_um* and the whole warp by a quarter of it,
    *correlation_radius_um* a local correlation's window radius. *options*
    sets any argument of FireANTs' registration over these (``{"iterations":
    [400, 200, 100], "scales": [4, 2, 1], "smooth_grad_sigma": 1.0}``; sigmas
    in grid pixels)."""

    smoothness_um: float = 80.0
    iterations: tuple[int, ...] = (100, 70, 50, 25)
    scales: tuple[int, ...] | None = None
    learning_rate: float = 0.8
    correlation_radius_um: float = 80.0
    options: Mapping[str, Any] | None = field(default=None, hash=False)

    greedy = False

    @property
    def parallel_fits(self) -> int:
        """How many sections a call fits together (:func:`_parallel_fits`)."""
        return _parallel_fits()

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
        (:class:`~langslice.core.geometry.registration.RegistrationMethod`)."""
        if regularizer is not None and not callable(regularizer):
            raise ValueError("a FireANTs regularizer is a callable of the warp")
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
        )
        metrics = _metrics(metric, grid.channels)
        local = regularizer is not None or any(callable(one) for one in metrics)
        forward, inverse, parameters, runtime_s, version = _called(
            _run_warp, local, self, grid, metrics, regularizer
        )
        step = DisplacementField(grid.field_image(forward), grid.field_image(inverse))
        return RegistrationResult(
            transform=after_initial(initial_transform, step),
            method=type(self).__name__,
            version=version,
            runtime_s=runtime_s,
            parameters=parameters,
        )


@dataclass(frozen=True)
class FireantsSyNRegistration(_WarpRegistration):
    """FireANTs' ``SyNRegistration``: a symmetric diffeomorphic deformation
    (:class:`_WarpRegistration` says what each setting is)."""


@dataclass(frozen=True)
class FireantsGreedyRegistration(_WarpRegistration):
    """FireANTs' ``GreedyRegistration``: one forward deformation, its inverse
    computed (:class:`_WarpRegistration` says what each setting is)."""

    greedy = True


def _run_warp(
    method: _WarpRegistration,
    grid: FixedGrid,
    metrics: tuple[Metric, ...],
    regularizer: Callable[[Any], Any] | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], float, str]:
    torch = import_fireants()
    from fireants.registration.greedy import GreedyRegistration
    from fireants.registration.syn import SyNRegistration
    from fireants.utils.util import compose_warp

    start = time.perf_counter()
    device = fit_device()
    greedy = method.greedy
    voxel_mm = float(np.mean(grid.spacing))
    update_sigma_mm = method.smoothness_um / 1000.0
    total_sigma_mm = update_sigma_mm * TOTAL_SIGMA_FRACTION
    grad_sigma = update_sigma_mm / voxel_mm
    warp_sigma = total_sigma_mm / voxel_mm
    kernel = _kernel_px(method.correlation_radius_um, grid)
    terms = list(zip(metrics, grid.weights, strict=True))
    overrides = dict(method.options or {})
    own_loss = overrides.get("loss_type", MASKED_LOSS) == MASKED_LOSS
    levels = len(method.iterations)
    scales = (
        [2**k for k in range(levels - 1, -1, -1)] if method.scales is None else list(method.scales)
    )
    height, width = grid.fixed.shape[:2]
    waited: list[float] = []

    def fit_once() -> tuple[np.ndarray, np.ndarray]:
        with (
            gpu_turn(device) as turn,
            _deterministic(device),
            _own_stream(device),
        ):
            waited.append(turn.waited_s)
            fixed = _batched(
                torch, grid, grid.fixed, grid.fixed_mask, device, mask_channel=own_loss
            )
            moving = _batched(
                torch, grid, grid.moving, grid.moving_mask, device, mask_channel=own_loss
            )
            kind: Any = GreedyRegistration if greedy else SyNRegistration
            loss = _channel_loss(torch, terms, kernel, regularizer)
            arguments: dict[str, Any] = {
                "scales": scales,
                "iterations": list(method.iterations),
                "loss_type": MASKED_LOSS,
                "custom_loss": loss,
                "optimizer": "SGD",
                "optimizer_lr": method.learning_rate,
                "optimizer_params": _sgd_options(),
                "smooth_grad_sigma": grad_sigma,
                "smooth_warp_sigma": warp_sigma,
                "progress_bar": False,
                "dtype": torch.float32,
                **overrides,
            }
            registration: Any = kind(fixed_images=fixed, moving_images=moving, **arguments)
            halves = (
                (registration.warp,) if greedy else (registration.fwd_warp, registration.rev_warp)
            )
            loss.warps = halves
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
                [(width - 1) / 2.0 * grid.spacing[0], (height - 1) / 2.0 * grid.spacing[1]],
                dtype=np.float64,
            )
            forward_mm = forward[0].detach().cpu().double().numpy() * to_mm
            inverse_mm = inverse[0].detach().cpu().double().numpy() * to_mm
            del registration, fixed, moving
            if device == "cuda":
                torch.cuda.empty_cache()
            return forward_mm, inverse_mm

    (forward_mm, inverse_mm), retries = retried_on_oom(device == "cuda", fit_once)
    options: dict[str, Any] = {
        "loss_terms": [[_named(one), weight] for one, weight in terms],
        "scales": scales,
        "iterations": list(method.iterations),
        "optimizer": "SGD, ANTs' step rule",
        "optimizer_lr": method.learning_rate,
        "smooth_grad_sigma_px": grad_sigma,
        "smooth_warp_sigma_px": warp_sigma,
        "update_sigma_mm": update_sigma_mm,
        "total_sigma_mm": total_sigma_mm,
        "cc_kernel_px": kernel,
        "regularizer": None if regularizer is None else _named(regularizer),
        "device": device,
        "random_seed": RANDOM_SEED,
        "deterministic": True,
        "overrides": {key: repr(value) for key, value in overrides.items()},
        "gpu_wait_s": round(sum(waited), 1),
        "oom_retries": retries,
    }
    if device == "cpu":
        options["threads"] = FIT_THREADS
    parameters = {"GreedyRegistration" if greedy else "SyNRegistration": options}
    version = f"fireants {FIREANTS_VERSION} (torch {torch.__version__}, {device})"
    return (
        np.ascontiguousarray(forward_mm, dtype=np.float32),
        np.ascontiguousarray(inverse_mm, dtype=np.float32),
        parameters,
        time.perf_counter() - start,
        version,
    )
