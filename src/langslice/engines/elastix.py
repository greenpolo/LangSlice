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
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.inversion import invert_px
from langslice.core.geometry.registration import (
    FixedGrid,
    Metric,
    RegistrationResult,
    after_initial,
    on_fixed_grid,
    per_channel,
)
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.engines.stain import FIT_THREADS, MUTUAL_INFORMATION_BINS, RANDOM_SEED
from langslice.runtime import executor
from langslice.runtime.files import scratch_folder
from langslice.runtime.machine import cpu_cores, free_memory_gib, global_threads
from langslice.runtime.slots import turn

if TYPE_CHECKING:
    from itk import ParameterObject

logger = logging.getLogger(__name__)

METRICS = {
    "mutual_information": "AdvancedMattesMutualInformation",
    "local_correlation": "AdvancedNormalizedCorrelation",
    "mean_squares": "AdvancedMeanSquares",
}
"""LangSlice's metric names as Elastix's; any other name is passed as Elastix's own."""

TRANSFORMS = {
    "affine": "AffineTransform",
    "similarity": "SimilarityTransform",
    "rigid": "EulerTransform",
}

BENDING_ENERGY = "TransformBendingEnergyPenalty"

ELASTIX_WORKERS = "elastix"


@dataclass(frozen=True)
class _Workers:
    """Elastix's affine worker processes: one for each ``FIT_THREADS`` of the machine's cores,
    kept by the calling process. A worker holds about *gib* GiB once it has loaded ITK, so a
    call fits its sections in the first and in as many more as have that much memory free
    when it starts."""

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


def registered(method: Any) -> ParameterObject:
    """Run *method* and return its transform parameters; a failed run raises ``RuntimeError``."""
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


def parameter_values(value: Any) -> tuple[str, ...]:
    """One Elastix parameter's value as its map holds it (strings, ``true``/``false``, lists)."""
    entries = value if isinstance(value, (list, tuple)) else [value]
    return tuple(
        ("true" if entry else "false") if isinstance(entry, bool) else str(entry)
        for entry in entries
    )


def with_parameters(
    parameter_map: Any, parameters: Mapping[str, Any] | None
) -> dict[str, tuple[str, ...]]:
    """*parameter_map*'s entries with *parameters* set over them."""
    held = {str(key): tuple(value) for key, value in parameter_map.items()}
    for key, value in (parameters or {}).items():
        held[str(key)] = parameter_values(value)
    return held


def elastix_metrics(metric: Metric | Sequence[Metric | None] | None, count: int) -> tuple[str, ...]:
    """One Elastix metric name per channel (mutual information by default);
    a callable is refused, since Elastix runs its metrics inside ITK."""
    names: list[str] = []
    for held in per_channel(metric, count, "mutual_information"):
        if not isinstance(held, str):
            raise ValueError(
                "Elastix takes metrics by name (mutual_information, local_correlation, "
                "mean_squares or one of Elastix's own); a metric of your own runs in a "
                "FireANTs method or a method of yours"
            )
        names.append(METRICS.get(held, held))
    return tuple(names)


def _image(array: np.ndarray, grid: FixedGrid, pixel: type[np.generic] = np.float32) -> Any:
    """An ITK image on *grid* (x = columns, y = rows, its physical units)."""
    itk = load_itk()

    result = itk.image_from_array(np.ascontiguousarray(array, dtype=pixel))
    result.SetSpacing([float(v) for v in grid.spacing])
    result.SetOrigin([float(v) for v in grid.origin])
    return result


def _method(grid: FixedGrid, parameter_object: Any, pairs: int) -> tuple[Any, Any]:
    """An ``ElastixRegistrationMethod`` of *grid*'s first pair of *pairs*, and the moving image."""
    itk = load_itk()

    def channel(images: np.ndarray, k: int) -> Any:
        return _image(images[..., k % grid.channels], grid)

    fixed, moving = channel(grid.fixed, 0), channel(grid.moving, 0)
    method = itk.registration.New(fixed, moving)
    masks = [
        None if mask is None else _image(mask.astype(np.uint8), grid, np.uint8)
        for mask in (grid.fixed_mask, grid.moving_mask)
    ]
    if masks[0] is not None:
        method.SetFixedMask(masks[0])
    if masks[1] is not None:
        method.SetMovingMask(masks[1])
    for k in range(1, pairs):
        method.AddFixedImage(channel(grid.fixed, k))
        method.AddMovingImage(channel(grid.moving, k))
        if masks[0] is not None:
            method.AddFixedMask(masks[0])
        if masks[1] is not None:
            method.AddMovingMask(masks[1])
    method.SetParameterObject(parameter_object)
    return method, moving


def _parameter_maps(transform: Any) -> list[dict[str, list[str]]]:
    return [
        {
            key: list(transform.GetParameterMap(i)[key])
            for key in transform.GetParameterMap(i).keys()
        }
        for i in range(transform.GetNumberOfParameterMaps())
    ]


def _weighted(pm: Any, names: Sequence[str], weights: Sequence[float]) -> None:
    """Set *pm*'s metrics, one per channel with its weight, each pyramid and sampler repeated."""
    count = len(names)
    pm["Metric"] = tuple(names)
    if count > 1:
        pm["Registration"] = ("MultiMetricMultiResolutionRegistration",)
        for k, weight in enumerate(weights):
            pm[f"Metric{k}Weight"] = (repr(float(weight)),)
    for key in ("FixedImagePyramid", "MovingImagePyramid", "Interpolator"):
        pm[key] = (pm[key][0],) * count
    pm["ImageSampler"] = ("RandomCoordinate",) * count


@dataclass(frozen=True)
class ElastixAffineRegistration:
    """Elastix's affine (``transform`` ``affine``; ``similarity`` or
    ``rigid``), a local refinement from the initial transform, never a search
    from scratch (``AutomaticTransformInitialization`` off): *resolutions*
    levels of *iterations* steps, *spatial_samples* random points a step,
    *histogram_bins* for mutual information. *parameters* sets any key of
    Elastix's parameter map over these (``{"MaximumNumberOfIterations":
    2000, "NumberOfResolutions": 5}``; a list gives one value per resolution
    or metric). ``register`` takes metrics by name and no regularizer."""

    transform: str = "affine"
    resolutions: int = 3
    iterations: int = 500
    spatial_samples: int = 4096
    histogram_bins: int = MUTUAL_INFORMATION_BINS
    random_seed: int = RANDOM_SEED
    parameters: Mapping[str, Any] | None = field(default=None, hash=False)

    @property
    def parallel_fits(self) -> int:
        """Sections fitted together, each in a worker process (:class:`_Workers`); one where
        the fit runs in the calling process."""
        workers = max(1, cpu_cores() // FIT_THREADS)
        free_gib = free_memory_gib()
        more = 0 if free_gib is None else int(free_gib // WORKERS.gib)
        return min(workers, 1 + more)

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
        if self.transform not in TRANSFORMS:
            raise ValueError(f"transform is one of {list(TRANSFORMS)}; got {self.transform!r}")
        if regularizer is not None:
            raise ValueError("Elastix's affine takes no regularizer")
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
        )
        names = elastix_metrics(metric, grid.channels)
        matrix, parameters, runtime_s, version = _in_workers(self, grid, names)
        return RegistrationResult(
            transform=after_initial(initial_transform, AffineTransform(matrix)),
            method=type(self).__name__,
            version=version,
            runtime_s=runtime_s,
            parameters=parameters,
        )


def elastix_in_workers() -> bool:
    """Whether Elastix affines run in worker processes (the cores hold more than one worker)."""
    return cpu_cores() // FIT_THREADS > 1


def _in_workers(
    method: ElastixAffineRegistration, grid: FixedGrid, names: tuple[str, ...]
) -> tuple[np.ndarray, dict[str, Any], float, str]:
    """:func:`run_affine` in a kept worker process holding :data:`FIT_THREADS` CPU slots."""
    if elastix_in_workers():
        try:
            return executor.run(
                run_affine,
                method,
                grid,
                names,
                cost=executor.Cost(cpu=FIT_THREADS),
                keep=ELASTIX_WORKERS,
            )
        except BrokenProcessPool as exc:
            logger.warning("an Elastix worker failed (%s): fitting here", exc)
    with turn("cpu", FIT_THREADS):
        return run_affine(method, grid, names)


def run_affine(
    method: ElastixAffineRegistration, grid: FixedGrid, names: tuple[str, ...]
) -> tuple[np.ndarray, dict[str, Any], float, str]:
    """Elastix's affine on *grid* from the identity: the 3x3 matrix taking a fixed point to the
    moving image's point, the parameters it ran, its runtime and Elastix's version; raises on a
    failed, non-finite or singular run.
    """
    itk = load_itk()

    start = time.perf_counter()
    parameter_object = itk.parameter_object.New()
    pm = parameter_object.GetDefaultParameterMap("affine")
    pm["Transform"] = (TRANSFORMS[method.transform],)
    pm["AutomaticTransformInitialization"] = ("false",)
    pm["AutomaticScalesEstimation"] = ("true",)
    _weighted(pm, names, grid.weights)
    pm["NumberOfHistogramBins"] = (str(method.histogram_bins),)
    pm["NumberOfResolutions"] = (str(method.resolutions),)
    pm["MaximumNumberOfIterations"] = (str(method.iterations),)
    pm["NumberOfSpatialSamples"] = (str(method.spatial_samples),)
    pm["NewSamplesEveryIteration"] = ("true",)
    pm["RandomSeed"] = (str(method.random_seed),)
    pm["ErodeMask"] = ("false",)
    pm["ErodeFixedMask"] = ("false",)
    pm["ErodeMovingMask"] = ("false",)
    pm["WriteResultImage"] = ("false",)
    held = with_parameters(pm, method.parameters)
    for key, value in held.items():
        pm[key] = value
    parameter_object.AddParameterMap(pm)
    with global_threads(itk.threader, FIT_THREADS):
        elastix, _moving = _method(grid, parameter_object, grid.channels)
        maps = _parameter_maps(registered(elastix))
    final = maps[-1]
    try:
        values = [float(v) for v in final["TransformParameters"]]
        centre = [float(v) for v in final["CenterOfRotationPoint"]]
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Elastix returned no affine parameters") from exc
    linear, translation = _linear_part(str(final["Transform"][0]), values)
    if len(centre) != 2:
        raise RuntimeError(f"Unexpected Elastix centre of rotation: {centre}")
    pivot = np.array(centre, dtype=np.float64)
    shift = pivot + translation - linear @ pivot
    matrix = np.array([[*linear[0], shift[0]], [*linear[1], shift[1]], [0.0, 0.0, 1.0]])
    if not np.isfinite(matrix).all() or abs(np.linalg.det(linear)) < 1e-6:
        raise RuntimeError("Elastix returned a non-finite or singular affine")
    parameters = {
        "requested": {key: list(value) for key, value in held.items()},
        "transform_parameter_maps": maps,
        "metrics": list(held["Metric"]),
        "weights": list(grid.weights),
        "threads": FIT_THREADS,
        "random_seed": method.random_seed,
    }
    moved = moved_warning(linear)
    if moved:
        parameters["warnings"] = [moved]
    version = f"itk-elastix (itk {itk.version})"
    return matrix, parameters, time.perf_counter() - start, version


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
class ElastixBSplineRegistration:
    """Elastix's B-spline deformation: control points every
    *grid_spacing_um* micrometres (the images are in millimetres), each
    channel's metric plus *bending_weight* times the regularizer (Elastix's
    bending energy penalty unless ``register`` names another of Elastix's
    penalties), *resolutions* levels of *iterations* steps. *parameters*
    sets any key of Elastix's parameter map over these (``{"Metric0Weight":
    1, "MaximumNumberOfIterations": [800, 400, 200]}``). On the CPU."""

    grid_spacing_um: float = 400.0
    bending_weight: float = 1.0
    resolutions: int = 3
    iterations: int = 500
    spatial_samples: int = 4096
    histogram_bins: int = MUTUAL_INFORMATION_BINS
    random_seed: int = RANDOM_SEED
    parameters: Mapping[str, Any] | None = field(default=None, hash=False)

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
        itk = load_itk()

        if regularizer is not None and not isinstance(regularizer, str):
            raise ValueError(
                "Elastix takes a regularizer by name (one of its penalties, such as "
                "TransformRigidityPenalty)"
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
        names = elastix_metrics(metric, grid.channels)
        parameter_object = itk.parameter_object.New()
        pm = parameter_object.GetDefaultParameterMap("bspline")
        penalty = BENDING_ENERGY if regularizer is None else str(regularizer)
        pm["Registration"] = ("MultiMetricMultiResolutionRegistration",)
        pm["Metric"] = (*names, penalty)
        for k, weight in enumerate((*grid.weights, self.bending_weight)):
            pm[f"Metric{k}Weight"] = (repr(float(weight)),)
        if grid.channels > 1:
            for key in ("FixedImagePyramid", "MovingImagePyramid", "Interpolator"):
                pm[key] = (pm[key][0],) * (grid.channels + 1)
        pm["FinalGridSpacingInPhysicalUnits"] = (repr(float(self.grid_spacing_um) / 1000.0),)
        pm["NumberOfResolutions"] = (str(self.resolutions),)
        pm["MaximumNumberOfIterations"] = (str(self.iterations),)
        pm["NumberOfHistogramBins"] = (str(self.histogram_bins),)
        pm["NumberOfSpatialSamples"] = (str(self.spatial_samples),)
        pm["ImageSampler"] = ("RandomCoordinate",) * (
            1 if grid.channels == 1 else grid.channels + 1
        )
        pm["NewSamplesEveryIteration"] = ("true",)
        pm["RandomSeed"] = (str(self.random_seed),)
        pm["ErodeMask"] = ("false",)
        pm["WriteResultImage"] = ("false",)
        held = with_parameters(pm, self.parameters)
        if "GridSpacingSchedule" not in (self.parameters or {}):
            levels = int(held["NumberOfResolutions"][0])
            held["GridSpacingSchedule"] = tuple(
                repr(float(2 ** (levels - 1 - level))) for level in range(levels)
            )
        for key, value in held.items():
            pm[key] = value
        parameter_object.AddParameterMap(pm)
        pairs = 1 if grid.channels == 1 else grid.channels + 1
        with turn("cpu", FIT_THREADS), global_threads(itk.threader, FIT_THREADS):
            elastix, moving_itk = _method(grid, parameter_object, pairs)
            transform = registered(elastix)
            with scratch_folder("langslice-transformix-") as scratch:
                transformix = itk.transformix.New(
                    moving_itk, transform, output_directory=str(scratch)
                )
                transformix.SetComputeDeformationField(True)
                transformix.UpdateLargestPossibleRegion()
                displacement = np.asarray(transformix.GetOutputDeformationField(), dtype=np.float32)
        spacing = np.asarray(grid.spacing, dtype=np.float32)
        inverse = invert_px(displacement / spacing, -displacement / spacing) * spacing
        step = DisplacementField(
            grid.field_image(np.ascontiguousarray(displacement)),
            grid.field_image(np.ascontiguousarray(inverse, dtype=np.float32)),
        )
        return RegistrationResult(
            transform=after_initial(initial_transform, step),
            method=type(self).__name__,
            version=f"itk-elastix (itk {itk.version})",
            runtime_s=time.perf_counter() - began,
            parameters={
                "requested": {key: list(value) for key, value in held.items()},
                "weights": list(grid.weights),
                "threads": FIT_THREADS,
                "random_seed": self.random_seed,
            },
        )
