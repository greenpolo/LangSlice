"""Elastix (itk-elastix) as registration methods: an affine and a B-spline."""

from __future__ import annotations

import functools
import importlib
import logging
import re
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.inversion import invert_px
from langslice.core.geometry.registration import (
    FIT,
    MASK_THRESHOLD,
    FixedGrid,
    Landmarks,
    Metric,
    RegistrationResult,
    after_initial,
    on_fixed_grid,
    per_channel,
)
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.runtime import executor
from langslice.runtime.files import scratch_folder
from langslice.runtime.machine import cpu_cores, free_memory_gib
from langslice.runtime.slots import turn

logger = logging.getLogger(__name__)

ParameterValue = str | int | float | bool | Sequence[str | int | float | bool]
"""One entry of Elastix's parameter map: a value, or one per resolution or metric."""

ParameterMap = dict[str, tuple[str, ...]]
Kind = Literal["affine", "bspline"]
ElastixTransform = Literal["affine", "similarity", "rigid"]

METRIC_NAMES: dict[Metric, str] = {
    "mutual_information": "AdvancedMattesMutualInformation",
    "local_correlation": "AdvancedNormalizedCorrelation",
    "mean_squares": "AdvancedMeanSquares",
}
TRANSFORM_NAMES: dict[ElastixTransform, str] = {
    "affine": "AffineTransform",
    "similarity": "SimilarityTransform",
    "rigid": "EulerTransform",
}
POINTS_METRIC = "CorrespondingPointsEuclideanDistanceMetric"
"""Elastix's landmark metric: the mean distance between the transformed fixed points and the
moving points. Elastix needs it last among the metrics."""
LANDMARK_REPEATS = 10
"""Elastix weighs every point of its landmark metric alike, so a landmark's weight is carried by
repeating it: the heaviest ten times, the others in proportion (a landmark under a twentieth of
the heaviest's weight drops out)."""
PER_IMAGE_PAIR = ("FixedImagePyramid", "MovingImagePyramid", "Interpolator")
"""The entries Elastix's default map holds once and a fit of several image pairs repeats."""

ELASTIX_WORKERS = "elastix"
WORKER_GIB = 0.3
"""What a worker holds with ITK loaded: a call fits in as many as the free memory holds."""

ITK_MODULES = (
    ("itk.elxParameterObjectPython", "elastixParameterObject"),
    ("itk.itkElastixRegistrationMethodPython", "itkElastixRegistrationMethodIF2IF2"),
    ("itk.itkTransformixFilterPython", "itkTransformixFilterIF2"),
)
"""Elastix's 2-D float32 classes in submodules that load 3 ITK modules, not ``itk``'s thirty."""

ITK_CONVERSIONS = (("_HAVE_TORCH", "torch"), ("_HAVE_XARRAY", "xarray"))
"""``itk.support.helpers`` flags that make ITK import a package; cleared if it is not loaded."""


@dataclass(frozen=True)
class Itk:
    """What this engine uses of ITK (:func:`load_itk`)."""

    version: str
    image_from_array: Callable[..., Any]
    parameter_object: Any
    registration: Any
    transformix: Any


_ITK_LOCK = threading.Lock()


def load_itk() -> Itk:
    """ITK's Elastix classes, loaded under a lock (ITK's lazy modules are not thread safe),
    without PyTorch or xarray where the process has not imported them, at ``FIT.threads``."""
    with _ITK_LOCK:
        import itk
        from itk.support import helpers

        for flag, package in ITK_CONVERSIONS:
            if package not in sys.modules and getattr(helpers, flag, False):
                setattr(helpers, flag, False)
        classes = [getattr(importlib.import_module(m), name) for m, name in ITK_MODULES]
        held: dict[str, Any] = {
            name: getattr(itk, name)
            for name in ("MultiThreaderBase", "PyBuffer", "image_from_array")
        }
        held["MultiThreaderBase"].SetGlobalDefaultNumberOfThreads(FIT.threads)
        version: object = getattr(itk, "__version__", "")
        return Itk(str(version), held["image_from_array"], *classes)


LOG_NAME = "elastix.log"
DESCRIPTION = r"^\s*Description:\s*(?:ITK ERROR:\s*)?(?:\w+\([0-9A-Fa-fx]+\):\s*)?(.+)$"
OUTSIDE = r"Too many samples map outside moving image buffer:\s*(\d+)\s*/\s*(\d+)"
REQUIRED_RATIO = 0.25


def stopped_message(log: str, raised: str) -> str:
    """Why a failed Elastix run stopped: its log's last error description, or ITK's *raised*."""
    found = re.findall(DESCRIPTION, log, flags=re.MULTILINE)
    if not found:
        return raised
    said = str(found[-1]).strip()
    outside = re.search(OUTSIDE, said)
    if outside is None:
        return f"Elastix stopped: {said}"
    asked = re.findall(r"\(RequiredRatioOfValidSamples\s+([0-9.eE+-]+)\)", log)
    required = float(asked[-1]) if asked else REQUIRED_RATIO
    return (
        f"Elastix stopped: {outside.group(1)} of {outside.group(2)} points sampled in the "
        f"section mask lay inside the atlas mask, under RequiredRatioOfValidSamples "
        f"({required:g}). Grow the atlas mask, start nearer (initial_transform=), or lower it "
        "in parameters="
    )


def _values(value: ParameterValue) -> tuple[str, ...]:
    """One parameter as Elastix's map holds it (strings, ``true``/``false``)."""
    entries = [value] if isinstance(value, str | int | float | bool) else list(value)
    return tuple(str(v).lower() if isinstance(v, bool) else str(v) for v in entries)


@dataclass(frozen=True)
class _Job:
    """One Elastix run for a worker: the default map of *kind*, *parameters* over it."""

    kind: Kind
    parameters: ParameterMap
    pairs: int
    grid: FixedGrid
    points: tuple[np.ndarray, np.ndarray] | None = None


def _images(
    itk: Itk, grid: FixedGrid, arrays: Sequence[np.ndarray], pixel: type[np.generic]
) -> list[Any]:
    """ITK images of *arrays* on *grid* (x = columns, y = rows, its physical units)."""
    images = [itk.image_from_array(np.ascontiguousarray(array, dtype=pixel)) for array in arrays]
    for image in images:
        image.SetSpacing([float(v) for v in grid.spacing])
        image.SetOrigin([float(v) for v in grid.origin])
    return images


def _write_points(path: Path, points: np.ndarray) -> str:
    """*points* ``(N, 2)`` in Elastix's point set file of physical points; its path."""
    rows = "\n".join(f"{x!r} {y!r}" for x, y in np.asarray(points, np.float64).tolist())
    path.write_text(f"point\n{len(points)}\n{rows}\n", encoding="utf-8")
    return str(path)


def _repeated(landmarks: Landmarks) -> tuple[np.ndarray, np.ndarray, float]:
    """The landmarks' points repeated by weight (:data:`LANDMARK_REPEATS`) and the metric
    weight that makes Elastix's mean the landmarks' weighted mean distance."""
    unit = float(landmarks.weights.max()) / LANDMARK_REPEATS
    repeats = np.rint(landmarks.weights / unit).astype(int)
    fixed = np.repeat(landmarks.fixed_points, repeats, axis=0)
    moving = np.repeat(landmarks.moving_points, repeats, axis=0)
    return fixed, moving, unit * float(repeats.sum()) / len(landmarks.weights)


def _registered(itk: Itk, job: _Job) -> tuple[Any, Any]:
    """Elastix run on *job*: its transform parameter object and its first moving image;
    ``RuntimeError`` saying what stopped a failed run."""
    grid = job.grid
    parameter_object = itk.parameter_object.New()
    pm = parameter_object.GetDefaultParameterMap(job.kind)
    for key in PER_IMAGE_PAIR:
        pm[key] = (pm[key][0],) * job.pairs
    for key, value in job.parameters.items():
        pm[key] = value
    parameter_object.AddParameterMap(pm)
    channels = [k % grid.channels for k in range(job.pairs)]
    fixed = _images(itk, grid, [grid.fixed[..., c] for c in channels], np.float32)
    moving = _images(itk, grid, [grid.moving[..., c] for c in channels], np.float32)
    method = itk.registration.New(fixed[0], moving[0])
    masks = [
        None
        if mask is None
        else _images(itk, grid, [(mask >= MASK_THRESHOLD).astype(np.uint8)], np.uint8)[0]
        for mask in (grid.fixed_mask, grid.moving_mask)
    ]
    for k in range(job.pairs):
        if k:
            method.AddFixedImage(fixed[k])
            method.AddMovingImage(moving[k])
        if masks[0] is not None:
            (method.AddFixedMask if k else method.SetFixedMask)(masks[0])
        if masks[1] is not None:
            (method.AddMovingMask if k else method.SetMovingMask)(masks[1])
    method.SetParameterObject(parameter_object)
    with scratch_folder("langslice-elastix-") as scratch:
        if job.points is not None:
            method.SetFixedPointSetFileName(
                _write_points(Path(scratch) / "fixed.txt", job.points[0])
            )
            method.SetMovingPointSetFileName(
                _write_points(Path(scratch) / "moving.txt", job.points[1])
            )
        method.LogToConsoleOff()
        method.LogToFileOn()
        method.SetOutputDirectory(str(scratch))
        method.SetLogFileName(LOG_NAME)
        try:
            method.UpdateLargestPossibleRegion()
        except RuntimeError as exc:
            try:
                log = (Path(scratch) / LOG_NAME).read_text(encoding="utf-8", errors="replace")
            except OSError:
                log = ""
            raise RuntimeError(stopped_message(log, str(exc))) from exc
        return method.GetTransformParameterObject(), moving[0]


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


def run_elastix(job: _Job) -> tuple[np.ndarray, str]:
    """The run from the identity, and Elastix's version: an affine's 3x3 matrix (fixed point to
    moving), or a B-spline's displacement ``(H, W, 2)`` per fixed pixel in the grid's units."""
    itk = load_itk()
    transform, moving = _registered(itk, job)
    version = f"itk-elastix (itk {itk.version})"
    if job.kind == "bspline":
        with scratch_folder("langslice-transformix-") as scratch:
            transformix = itk.transformix.New(moving, transform, output_directory=str(scratch))
            transformix.ComputeDeformationFieldOn()
            transformix.UpdateLargestPossibleRegion()
            field = np.asarray(transformix.GetOutputDeformationField(), dtype=np.float32)
        return np.ascontiguousarray(field), version
    final = transform.GetParameterMap(transform.GetNumberOfParameterMaps() - 1)
    try:
        values = [float(v) for v in final["TransformParameters"]]
        centre = np.array([float(v) for v in final["CenterOfRotationPoint"]], dtype=np.float64)
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Elastix returned no affine parameters") from exc
    linear, translation = _linear_part(str(final["Transform"][0]), values)
    shift = centre + translation - linear @ centre
    matrix = np.array([[*linear[0], shift[0]], [*linear[1], shift[1]], [0.0, 0.0, 1.0]])
    if not np.isfinite(matrix).all() or abs(np.linalg.det(linear)) < 1e-6:
        raise RuntimeError("Elastix returned a non-finite or singular affine")
    return matrix, version


def elastix_in_workers() -> bool:
    """Whether Elastix runs in worker processes (the cores hold more than one)."""
    return cpu_cores() // FIT.threads > 1


def _parallel_fits() -> int:
    free_gib = free_memory_gib()
    more = 0 if free_gib is None else int(free_gib // WORKER_GIB)
    return min(max(1, cpu_cores() // FIT.threads), 1 + more)


def _in_workers(job: _Job) -> tuple[np.ndarray, str]:
    """:func:`run_elastix` in a kept worker process holding ``FIT.threads`` CPU slots, or here."""
    if elastix_in_workers():
        try:
            cost = executor.Cost(cpu=FIT.threads)
            task = functools.partial(run_elastix, job)
            return executor.run(task, cost=cost, keep=ELASTIX_WORKERS)
        except BrokenProcessPool as exc:
            logger.warning("an Elastix worker failed (%s): fitting here", exc)
    with turn("cpu", FIT.threads):
        return run_elastix(job)


MAX_ROTATION_DEG = 30.0
SCALES = (0.67, 1.5)
"""How far an affine fit may turn and scale from its start before :func:`moved_warning` warns."""


def moved_warning(linear: np.ndarray) -> str:
    """A warning when the fitted 2x2 *linear* step turned or scaled far; empty otherwise."""
    rotation = float(
        np.degrees(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1]))
    )
    scale = float(np.sqrt(abs(np.linalg.det(linear))))
    moved = [f"rotated {rotation:.0f} degrees"] if abs(rotation) > MAX_ROTATION_DEG else []
    if not SCALES[0] <= scale <= SCALES[1]:
        moved.append(f"scaled {scale:.2f}x")
    if not moved:
        return ""
    return (
        f"the affine fit moved far from its start: {' and '.join(moved)} relative to it. "
        "Look at the overlay before writing it."
    )


def _job(
    method: ElastixAffineRegistration | ElastixBSplineRegistration,
    kind: Kind,
    grid: FixedGrid,
    metric: Metric | Sequence[Metric] | None,
    own: Mapping[str, ParameterValue],
    *,
    penalty: tuple[str, float] | None = None,
) -> _Job:
    """The run of *method*: a metric per channel (then *penalty*, then the grid's landmarks),
    *own* and ``parameters`` over."""
    metrics = [METRIC_NAMES[one] for one in per_channel(metric, grid.channels)]
    weights = list(grid.weights)
    if penalty is not None:
        metrics.append(penalty[0])
        weights.append(penalty[1])
    points = None
    if grid.landmarks is not None:
        fixed_points, moving_points, weight = _repeated(grid.landmarks)
        points = (fixed_points, moving_points)
        metrics.append(POINTS_METRIC)
        weights.append(weight)
    held: ParameterMap = {
        "Metric": tuple(metrics),
        "NumberOfResolutions": (str(method.resolutions),),
        "MaximumNumberOfIterations": (str(method.iterations),),
        "NumberOfHistogramBins": (str(method.histogram_bins),),
        "NumberOfSpatialSamples": (str(method.spatial_samples),),
        "NewSamplesEveryIteration": ("true",),
        "RandomSeed": (str(method.random_seed),),
        "ErodeMask": ("false",),
        "WriteResultImage": ("false",),
        "ImageSampler": ("RandomCoordinate",) * (1 if grid.channels == 1 else len(metrics)),
        **{key: _values(value) for key, value in own.items()},
    }
    if len(metrics) > 1:
        held["Registration"] = ("MultiMetricMultiResolutionRegistration",)
        held.update({f"Metric{k}Weight": (repr(float(w)),) for k, w in enumerate(weights)})
    given = method.parameters or {}
    held.update({str(key): _values(value) for key, value in given.items()})
    if kind == "bspline" and "GridSpacingSchedule" not in given:
        levels = int(held["NumberOfResolutions"][0])
        held["GridSpacingSchedule"] = tuple(
            repr(float(2 ** (levels - 1 - level))) for level in range(levels)
        )
    return _Job(kind, held, 1 if grid.channels == 1 else len(held["Metric"]), grid, points)


@dataclass(frozen=True)
class ElastixAffineRegistration:
    """Elastix's affine (``transform`` ``affine``; ``similarity`` or ``rigid``), a local
    refinement from the initial transform, never a search: *resolutions* levels of *iterations*
    steps, *spatial_samples* random points a step, *histogram_bins* for mutual information.
    *parameters* sets any key of Elastix's parameter map over these
    (``{"MaximumNumberOfIterations": 2000}``; a list gives one value per resolution or metric)."""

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
        landmarks: Landmarks | None = None,
    ) -> RegistrationResult:
        """Register *moving* to *fixed* (``RegistrationMethod``); *landmarks* add Elastix's
        corresponding-points metric, weighed as ``Landmarks`` says."""
        if self.transform not in TRANSFORM_NAMES:
            raise ValueError(
                f"transform is one of {', '.join(TRANSFORM_NAMES)}; got {self.transform!r}"
            )
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
            landmarks=landmarks,
        )
        own: dict[str, ParameterValue] = {
            "Transform": TRANSFORM_NAMES[self.transform],
            "AutomaticTransformInitialization": False,
            "AutomaticScalesEstimation": True,
            "ErodeFixedMask": False,
            "ErodeMovingMask": False,
        }
        matrix, version = _in_workers(_job(self, "affine", grid, metric, own))
        return RegistrationResult(
            transform=after_initial(initial_transform, AffineTransform(matrix)),
            method=type(self).__name__,
            version=version,
            warning=moved_warning(matrix[:2, :2]),
        )


@dataclass(frozen=True)
class ElastixBSplineRegistration:
    """Elastix's B-spline deformation: control points every *grid_spacing_um* micrometres, each
    channel's metric plus *bending_weight* times *penalty* (another Elastix penalty by name,
    such as ``TransformRigidityPenalty``); the other settings and the workers as the affine's."""

    grid_spacing_um: float = 400.0
    bending_weight: float = 1.0
    penalty: str = "TransformBendingEnergyPenalty"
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
        landmarks: Landmarks | None = None,
    ) -> RegistrationResult:
        """Register *moving* to *fixed* (``RegistrationMethod``); *landmarks* add Elastix's
        corresponding-points metric, weighed as ``Landmarks`` says."""
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
            landmarks=landmarks,
        )
        own = {"FinalGridSpacingInPhysicalUnits": repr(float(self.grid_spacing_um) / 1000.0)}
        penalty = (self.penalty, self.bending_weight)
        job = _job(self, "bspline", grid, metric, own, penalty=penalty)
        displacement, version = _in_workers(job)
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
        )
