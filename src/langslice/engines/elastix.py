"""Elastix (itk-elastix) as registration methods: an affine and a B-spline."""

from __future__ import annotations

import importlib
import logging
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.inversion import invert_px
from langslice.core.geometry.registration import (
    FIT,
    FixedGrid,
    Metric,
    RegistrationResult,
    after_initial,
    on_fixed_grid,
    per_channel,
)
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.runtime import executor
from langslice.runtime.files import scratch_folder
from langslice.runtime.machine import cpu_cores, free_memory_gib, global_threads
from langslice.runtime.slots import turn

logger = logging.getLogger(__name__)

_R = TypeVar("_R")

ParameterValue = str | int | float | bool | Sequence[str | int | float | bool]
"""One entry of Elastix's parameter map as a caller gives it: a value, or one per resolution
or metric."""

ParameterMap = dict[str, tuple[str, ...]]
"""Elastix's parameter map entries, as its ``ParameterObject`` holds them."""

ElastixTransform = Literal["affine", "similarity", "rigid"]

METRIC_NAMES: dict[Metric, str] = {
    "mutual_information": "AdvancedMattesMutualInformation",
    "local_correlation": "AdvancedNormalizedCorrelation",
    "mean_squares": "AdvancedMeanSquares",
}
"""LangSlice's metric names as Elastix's; another of Elastix's goes in ``parameters``."""

TRANSFORM_NAMES: dict[ElastixTransform, str] = {
    "affine": "AffineTransform",
    "similarity": "SimilarityTransform",
    "rigid": "EulerTransform",
}

BENDING_ENERGY = "TransformBendingEnergyPenalty"
PER_IMAGE_PAIR = ("FixedImagePyramid", "MovingImagePyramid", "Interpolator")
"""The entries Elastix's default map holds once and a fit of several image pairs repeats."""

ELASTIX_WORKERS = "elastix"


@dataclass(frozen=True)
class _Workers:
    """Elastix's worker processes: one for each ``FIT.threads`` of the machine's cores, kept by
    the calling process. A worker holds about *gib* GiB once it has loaded ITK, so a call fits
    its sections in the first and in as many more as have that much memory free when it
    starts."""

    gib: float = 0.3


WORKERS = _Workers()


@dataclass(frozen=True)
class _Wrapping:
    """Where itk-elastix holds what this engine uses, each a submodule of ``itk`` and its class
    for 2-D ``float32`` images, and the attributes of ``itk`` it uses beside them.
    ``itk.ElastixRegistrationMethod`` is the same registration class, but reaching it through
    ``itk`` first loads the thirty ITK modules that Elastix's wrapping names, most of which no
    fit uses; the submodules load ITK's common, mesh and transform modules alone.

    *conversions* are the flags of ``itk.support.helpers`` that say PyTorch and xarray are
    installed, each with its package. While one is set, every ITK module imports that package
    as it loads, so that ITK's functions can take its arrays; :func:`load_itk` clears the flag
    of a package the process has not imported, and ITK's functions then read such an array as
    a plain array for the rest of the process."""

    parameter_object: tuple[str, str] = ("itk.elxParameterObjectPython", "elastixParameterObject")
    registration: tuple[str, str] = (
        "itk.itkElastixRegistrationMethodPython",
        "itkElastixRegistrationMethodIF2IF2",
    )
    transformix: tuple[str, str] = ("itk.itkTransformixFilterPython", "itkTransformixFilterIF2")
    attributes: tuple[str, ...] = ("MultiThreaderBase", "PyBuffer", "image_from_array")
    conversions: tuple[tuple[str, str], ...] = (
        ("_HAVE_TORCH", "torch"),
        ("_HAVE_XARRAY", "xarray"),
    )


WRAPPING = _Wrapping()


@dataclass(frozen=True)
class Itk:
    """What this engine uses of ITK (:func:`load_itk`): its *version*, ``image_from_array``,
    the *threader* class that holds the global thread count, and Elastix's parameter object,
    registration method and transformix filter classes for 2-D ``float32`` images."""

    version: str
    image_from_array: Callable[..., Any]
    threader: Any
    parameter_object: Any
    registration: Any
    transformix: Any


_itk_lock = threading.Lock()


def load_itk() -> Itk:
    """Everything this engine uses of ITK, loaded (:class:`_Wrapping`), without PyTorch or
    xarray where the process has not imported them. ``itk`` loads its modules lazily, so two
    threads touching an attribute of it first can see a half-initialised module; the load runs
    under a lock.
    """
    with _itk_lock:
        import itk
        from itk.support import helpers

        for flag, package in WRAPPING.conversions:
            if package not in sys.modules and getattr(helpers, flag, False):
                setattr(helpers, flag, False)
        parameter_object, registration, transformix = (
            getattr(importlib.import_module(module), name)
            for module, name in (
                WRAPPING.parameter_object,
                WRAPPING.registration,
                WRAPPING.transformix,
            )
        )
        for name in WRAPPING.attributes:
            getattr(itk, name)
        return Itk(
            version=str(itk.__version__),
            image_from_array=itk.image_from_array,
            threader=itk.MultiThreaderBase,
            parameter_object=parameter_object,
            registration=registration,
            transformix=transformix,
        )


@dataclass(frozen=True)
class _Stopped:
    """How a failed Elastix run is told."""

    log_name: str = "elastix.log"
    description: str = r"^\s*Description:\s*(?:ITK ERROR:\s*)?(?:\w+\([0-9A-Fa-fx]+\):\s*)?(.+)$"
    outside: str = r"Too many samples map outside moving image buffer:\s*(\d+)\s*/\s*(\d+)"
    required: float = 0.25
    way_out: str = (
        "Elastix stopped: {found} of {wanted} points sampled in the section mask lay inside "
        "the atlas mask, under RequiredRatioOfValidSamples ({required:g}). Grow the atlas "
        "mask, start nearer (initial_transform=), or lower it in parameters="
    )


STOPPED = _Stopped()


def stopped_message(log: str, raised: str) -> str:
    """A failed Elastix run's last log error description, or ITK's own text *raised*."""
    found = re.findall(STOPPED.description, log, flags=re.MULTILINE)
    if not found:
        return raised
    said = str(found[-1]).strip()
    outside = re.search(STOPPED.outside, said)
    if outside is None:
        return f"Elastix stopped: {said}"
    required = STOPPED.required
    asked = re.findall(r"\(RequiredRatioOfValidSamples\s+([0-9.eE+-]+)\)", log)
    if asked:
        required = float(asked[-1])
    return STOPPED.way_out.format(
        found=outside.group(1), wanted=outside.group(2), required=required
    )


def _values(value: ParameterValue) -> tuple[str, ...]:
    """One parameter's value as Elastix's map holds it (strings, ``true``/``false``)."""
    entries = [value] if isinstance(value, (str, int, float, bool)) else list(value)
    return tuple(
        ("true" if entry else "false") if isinstance(entry, bool) else str(entry)
        for entry in entries
    )


def _metric_names(metric: Metric | Sequence[Metric] | None, channels: int) -> tuple[str, ...]:
    """One Elastix metric name per channel (mutual information by default)."""
    return tuple(METRIC_NAMES[one] for one in per_channel(metric, channels))


@dataclass(frozen=True)
class _Job:
    """One Elastix run as a worker process takes it: Elastix's default map of *kind*, each of
    its :data:`PER_IMAGE_PAIR` entries repeated *pairs* times, *parameters* set over it, on
    *pairs* image pairs of *grid* (a single-channel grid has one pair)."""

    kind: Literal["affine", "bspline"]
    parameters: ParameterMap
    pairs: int
    grid: FixedGrid


def _job(
    method: ElastixAffineRegistration | ElastixBSplineRegistration,
    kind: Literal["affine", "bspline"],
    grid: FixedGrid,
    metrics: tuple[str, ...],
    weights: tuple[float, ...],
    own: ParameterMap,
) -> _Job:
    """The run of *method*: *metrics* with their *weights* (an image metric per channel, then
    any penalty), the method's resolutions, iterations, sampling and seed, *own* (the kind's
    entries), and the caller's ``parameters`` over them all."""
    count = len(metrics)
    held: ParameterMap = {
        "Metric": metrics,
        "NumberOfResolutions": (str(method.resolutions),),
        "MaximumNumberOfIterations": (str(method.iterations),),
        "NumberOfHistogramBins": (str(method.histogram_bins),),
        "NumberOfSpatialSamples": (str(method.spatial_samples),),
        "NewSamplesEveryIteration": ("true",),
        "RandomSeed": (str(method.random_seed),),
        "ErodeMask": ("false",),
        "WriteResultImage": ("false",),
        "ImageSampler": ("RandomCoordinate",) * (1 if grid.channels == 1 else count),
        **own,
    }
    if count > 1:
        held["Registration"] = ("MultiMetricMultiResolutionRegistration",)
        held.update({f"Metric{k}Weight": (repr(float(w)),) for k, w in enumerate(weights)})
    given = method.parameters or {}
    held.update({str(key): _values(value) for key, value in given.items()})
    if kind == "bspline" and "GridSpacingSchedule" not in given:
        levels = int(held["NumberOfResolutions"][0])
        held["GridSpacingSchedule"] = tuple(
            repr(float(2 ** (levels - 1 - level))) for level in range(levels)
        )
    return _Job(kind, held, 1 if grid.channels == 1 else len(held["Metric"]), grid)


def _image(itk: Itk, array: np.ndarray, grid: FixedGrid, pixel: type[np.generic]) -> Any:
    """An ITK image on *grid* (x = columns, y = rows, its physical units)."""
    result = itk.image_from_array(np.ascontiguousarray(array, dtype=pixel))
    result.SetSpacing([float(v) for v in grid.spacing])
    result.SetOrigin([float(v) for v in grid.origin])
    return result


def _elastix(itk: Itk, job: _Job) -> tuple[Any, Any]:
    """Elastix's registration method set up for *job*, and its first moving image."""
    grid = job.grid
    parameter_object = itk.parameter_object.New()
    pm = parameter_object.GetDefaultParameterMap(job.kind)
    for key in PER_IMAGE_PAIR:
        pm[key] = (pm[key][0],) * job.pairs
    for key, value in job.parameters.items():
        pm[key] = value
    parameter_object.AddParameterMap(pm)

    def channel(images: np.ndarray, k: int) -> Any:
        return _image(itk, images[..., k % grid.channels], grid, np.float32)

    moving = channel(grid.moving, 0)
    method = itk.registration.New(channel(grid.fixed, 0), moving)
    masks = [
        None if mask is None else _image(itk, mask.astype(np.uint8), grid, np.uint8)
        for mask in (grid.fixed_mask, grid.moving_mask)
    ]
    for k in range(job.pairs):
        if k:
            method.AddFixedImage(channel(grid.fixed, k))
            method.AddMovingImage(channel(grid.moving, k))
        if masks[0] is not None:
            (method.AddFixedMask if k else method.SetFixedMask)(masks[0])
        if masks[1] is not None:
            (method.AddMovingMask if k else method.SetMovingMask)(masks[1])
    method.SetParameterObject(parameter_object)
    return method, moving


def registered(method: Any) -> Any:
    """Run Elastix's *method* and return its transform parameter object; a failed run raises
    ``RuntimeError`` with what Elastix's log says stopped it."""
    with scratch_folder("langslice-elastix-") as scratch:
        method.SetLogToConsole(False)
        method.SetLogToFile(True)
        method.SetOutputDirectory(str(scratch))
        method.SetLogFileName(STOPPED.log_name)
        try:
            method.UpdateLargestPossibleRegion()
        except RuntimeError as exc:
            try:
                log = (Path(scratch) / STOPPED.log_name).read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                log = ""
            raise RuntimeError(stopped_message(log, str(exc))) from exc
        return method.GetTransformParameterObject()


def run_affine(job: _Job) -> tuple[np.ndarray, str]:
    """Elastix's affine run *job* on its grid from the identity: the 3x3 matrix taking a fixed
    point to the moving image's point, and Elastix's version; raises on a failed, non-finite or
    singular run."""
    itk = load_itk()
    with global_threads(itk.threader, FIT.threads):
        method, _moving = _elastix(itk, job)
        transform = registered(method)
    final = transform.GetParameterMap(transform.GetNumberOfParameterMaps() - 1)
    try:
        values = [float(v) for v in final["TransformParameters"]]
        centre = np.array([float(v) for v in final["CenterOfRotationPoint"]], dtype=np.float64)
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Elastix returned no affine parameters") from exc
    linear, translation = _linear_part(str(final["Transform"][0]), values)
    if centre.shape != (2,):
        raise RuntimeError(f"Unexpected Elastix centre of rotation: {centre}")
    shift = centre + translation - linear @ centre
    matrix = np.array([[*linear[0], shift[0]], [*linear[1], shift[1]], [0.0, 0.0, 1.0]])
    if not np.isfinite(matrix).all() or abs(np.linalg.det(linear)) < 1e-6:
        raise RuntimeError("Elastix returned a non-finite or singular affine")
    return matrix, f"itk-elastix (itk {itk.version})"


def run_bspline(job: _Job) -> tuple[np.ndarray, str]:
    """Elastix's B-spline run *job* on its grid from the identity: the displacement ``(H, W, 2)``
    in the grid's physical units at every fixed pixel, and Elastix's version."""
    itk = load_itk()
    with global_threads(itk.threader, FIT.threads):
        method, moving = _elastix(itk, job)
        transform = registered(method)
        with scratch_folder("langslice-transformix-") as scratch:
            transformix = itk.transformix.New(moving, transform, output_directory=str(scratch))
            transformix.SetComputeDeformationField(True)
            transformix.UpdateLargestPossibleRegion()
            displacement = np.asarray(transformix.GetOutputDeformationField(), dtype=np.float32)
    return np.ascontiguousarray(displacement), f"itk-elastix (itk {itk.version})"


def elastix_in_workers() -> bool:
    """Whether Elastix runs in worker processes (the cores hold more than one worker)."""
    return cpu_cores() // FIT.threads > 1


def _parallel_fits() -> int:
    """Sections fitted together, each in a worker process (:class:`_Workers`); one where the
    fit runs in the calling process."""
    workers = max(1, cpu_cores() // FIT.threads)
    free_gib = free_memory_gib()
    more = 0 if free_gib is None else int(free_gib // WORKERS.gib)
    return min(workers, 1 + more)


def _in_workers(run: Callable[[_Job], _R], job: _Job) -> _R:
    """``run(job)`` in a kept worker process holding ``FIT.threads`` CPU slots, or here."""
    if elastix_in_workers():
        try:
            return executor.run(run, job, cost=executor.Cost(cpu=FIT.threads), keep=ELASTIX_WORKERS)
        except BrokenProcessPool as exc:
            logger.warning("an Elastix worker failed (%s): fitting here", exc)
    with turn("cpu", FIT.threads):
        return run(job)


@dataclass(frozen=True)
class _FarMove:
    """How far an affine fit may turn (degrees) and scale from its start before
    :func:`moved_warning` warns."""

    max_rotation_deg: float = 30.0
    min_scale: float = 0.67
    max_scale: float = 1.5


FAR_MOVE = _FarMove()


def moved_warning(linear: np.ndarray) -> str:
    """A warning when the fitted 2x2 *linear* part, relative to the start the fit began from,
    turned or scaled past :data:`FAR_MOVE`; empty otherwise. The fit is never changed.
    """
    rotation = float(
        np.degrees(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1]))
    )
    scale = float(np.sqrt(abs(np.linalg.det(linear))))
    moved = []
    if abs(rotation) > FAR_MOVE.max_rotation_deg:
        moved.append(f"rotated {rotation:.0f} degrees")
    if not FAR_MOVE.min_scale <= scale <= FAR_MOVE.max_scale:
        moved.append(f"scaled {scale:.2f}x")
    if not moved:
        return ""
    return (
        f"the affine fit moved far from its start: {' and '.join(moved)} relative to it. "
        "Look at the overlay before writing it."
    )


def _linear_part(kind: str, values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """The 2x2 linear part and translation of an Elastix 2-D transform's parameters."""
    if kind == "AffineTransform" and len(values) == 6:
        return np.array(values[:4], dtype=np.float64).reshape(2, 2), np.array(values[4:])
    if kind == "SimilarityTransform" and len(values) == 4:
        scale, angle = values[0], values[1]
    elif kind == "EulerTransform" and len(values) == 3:
        scale, angle = 1.0, values[0]
    else:
        raise RuntimeError(f"Unexpected Elastix parameters for {kind}: {values}")
    cos, sin = np.cos(angle), np.sin(angle)
    return scale * np.array([[cos, -sin], [sin, cos]]), np.array(values[-2:], dtype=np.float64)


@dataclass(frozen=True)
class ElastixAffineRegistration:
    """Elastix's affine (``transform`` ``affine``; ``similarity`` or ``rigid``), a local
    refinement from the initial transform, never a search from scratch
    (``AutomaticTransformInitialization`` off): *resolutions* levels of *iterations* steps,
    *spatial_samples* random points a step, *histogram_bins* for mutual information.
    *parameters* sets any key of Elastix's parameter map over these
    (``{"MaximumNumberOfIterations": 2000, "NumberOfResolutions": 5}``; a list gives one value
    per resolution or metric)."""

    transform: ElastixTransform = "affine"
    resolutions: int = 3
    iterations: int = 500
    spatial_samples: int = 4096
    histogram_bins: int = FIT.mutual_information_bins
    random_seed: int = FIT.random_seed
    parameters: Mapping[str, ParameterValue] | None = field(default=None, hash=False)

    @property
    def parallel_fits(self) -> int:
        """Sections fitted together, each in a worker process."""
        return _parallel_fits()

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
    ) -> RegistrationResult:
        """Register *moving* to *fixed*
        (:class:`~langslice.core.geometry.registration.RegistrationMethod`)."""
        if self.transform not in TRANSFORM_NAMES:
            raise ValueError(
                f"transform is one of {', '.join(TRANSFORM_NAMES)}; got {self.transform!r}"
            )
        began = time.perf_counter()
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
        )
        own: ParameterMap = {
            "Transform": (TRANSFORM_NAMES[self.transform],),
            "AutomaticTransformInitialization": ("false",),
            "AutomaticScalesEstimation": ("true",),
            "ErodeFixedMask": ("false",),
            "ErodeMovingMask": ("false",),
        }
        names = _metric_names(metric, grid.channels)
        job = _job(self, "affine", grid, names, grid.weights, own)
        matrix, version = _in_workers(run_affine, job)
        return RegistrationResult(
            transform=after_initial(initial_transform, AffineTransform(matrix)),
            method=type(self).__name__,
            version=version,
            runtime_s=time.perf_counter() - began,
            warning=moved_warning(matrix[:2, :2]),
        )


@dataclass(frozen=True)
class ElastixBSplineRegistration:
    """Elastix's B-spline deformation: control points every *grid_spacing_um* micrometres (the
    images are in millimetres), each channel's metric plus *bending_weight* times *penalty*
    (Elastix's bending energy penalty, or another of its penalties by name, such as
    ``TransformRigidityPenalty``), *resolutions* levels of *iterations* steps. *parameters* sets
    any key of Elastix's parameter map over these (``{"Metric0Weight": 1,
    "MaximumNumberOfIterations": [800, 400, 200]}``). On the CPU, in worker processes as the
    affine."""

    grid_spacing_um: float = 400.0
    bending_weight: float = 1.0
    penalty: str = BENDING_ENERGY
    resolutions: int = 3
    iterations: int = 500
    spatial_samples: int = 4096
    histogram_bins: int = FIT.mutual_information_bins
    random_seed: int = FIT.random_seed
    parameters: Mapping[str, ParameterValue] | None = field(default=None, hash=False)

    @property
    def parallel_fits(self) -> int:
        """Sections fitted together, each in a worker process."""
        return _parallel_fits()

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
    ) -> RegistrationResult:
        """Register *moving* to *fixed*
        (:class:`~langslice.core.geometry.registration.RegistrationMethod`)."""
        began = time.perf_counter()
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
        )
        names = (*_metric_names(metric, grid.channels), self.penalty)
        spacing_mm = float(self.grid_spacing_um) / 1000.0
        own: ParameterMap = {"FinalGridSpacingInPhysicalUnits": (repr(spacing_mm),)}
        job = _job(self, "bspline", grid, names, (*grid.weights, self.bending_weight), own)
        displacement, version = _in_workers(run_bspline, job)
        spacing = np.asarray(grid.spacing, dtype=np.float32)
        inverse = invert_px(displacement / spacing, -displacement / spacing) * spacing
        step = DisplacementField(
            grid.field_image(displacement),
            grid.field_image(np.ascontiguousarray(inverse, dtype=np.float32)),
        )
        return RegistrationResult(
            transform=after_initial(initial_transform, step),
            method=type(self).__name__,
            version=version,
            runtime_s=time.perf_counter() - began,
        )
