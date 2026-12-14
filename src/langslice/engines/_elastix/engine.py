"""Elastix's affine on plain arrays: a fixed image, a moving image, their masks.

:func:`fit_elastix_affine` returns an affine in millimetres on the working
grid (:class:`AffineResult`), in a kept process pool when
:func:`elastix_in_workers` says so. Elastix runs with mutual information on
:data:`~langslice.engines._shared.stain.FIT_THREADS` threads and a fixed seed
for its random sampler, so identical inputs give identical results.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.fits.deformable.building import (
    EngineInputs,
)
from langslice.core.fits.deformable.settings import (
    ELASTIX_STAIN_METRIC,
)
from langslice.engines._shared.affine import AffineResult
from langslice.engines._shared.stain import FIT_THREADS, MUTUAL_INFORMATION_BINS, RANDOM_SEED
from langslice.runtime.cores import cpu_turn
from langslice.runtime.machine import cpu_cores, global_threads
from langslice.runtime.pool import drop_process_pool, kept_process_pool

if TYPE_CHECKING:
    from itk import Image, ParameterObject


logger = logging.getLogger(__name__)


ELASTIX_SPATIAL_SAMPLES = 4096


ELASTIX_METRIC = "AdvancedMattesMutualInformation"


def _elastix_image(
    array: np.ndarray,
    inputs: EngineInputs,
    pixel: type[np.generic] = np.float32,
) -> Image:
    """An ITK image on the working grid (x = columns, y = rows, millimetres)."""
    import itk

    result = itk.image_from_array(np.ascontiguousarray(array, dtype=pixel))
    result.SetSpacing([float(v) for v in inputs.spacing_mm])
    result.SetOrigin([float(v) for v in inputs.origin_mm])
    return result


CHANNEL_METRICS = {
    "mutual_information": ELASTIX_METRIC,
    "local_correlation": "AdvancedNormalizedCorrelation",
    "mean_squares": "AdvancedMeanSquares",
}


def metric_terms(inputs: EngineInputs) -> list[tuple[str, float]]:
    """Elastix's metric and weight for each image pair, in order: the first
    pair and the edges by mutual information (the edges at their weight),
    then each of the caller's channels by its own metric (Elastix's
    normalized correlation for ``local_correlation``)."""
    terms = [(ELASTIX_METRIC, 1.0)]
    if inputs.fixed_edges is not None and inputs.moving_edges is not None:
        terms.append((ELASTIX_METRIC, float(inputs.edge_weight)))
    terms.extend(
        (CHANNEL_METRICS[channel.metric or "mutual_information"], float(channel.weight))
        for channel in inputs.channels
    )
    return terms


def paired_images(inputs: EngineInputs) -> list[tuple[Image, Image]]:
    """The image pairs after the first, in :func:`metric_terms`' order."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if inputs.fixed_edges is not None and inputs.moving_edges is not None:
        pairs.append((inputs.fixed_edges, inputs.moving_edges))
    pairs.extend((channel.fixed, channel.moving) for channel in inputs.channels)
    return [
        (_elastix_image(fixed, inputs), _elastix_image(moving, inputs)) for fixed, moving in pairs
    ]


def _elastix_register(
    inputs: EngineInputs,
    parameter_object: ParameterObject,
    extra_pairs: list[tuple[Image, Image]],
) -> tuple[Image, ParameterObject]:
    """Run one Elastix registration of the intensity pair plus *extra_pairs*.

    Every pair shares the fixed and moving masks. Returns the moving image
    and the transform parameter object.
    """
    import itk

    fixed = _elastix_image(inputs.fixed, inputs)
    moving = _elastix_image(inputs.moving, inputs)
    fixed_mask = _elastix_image(inputs.fixed_mask.astype(np.uint8), inputs, np.uint8)
    moving_mask = _elastix_image(inputs.moving_mask.astype(np.uint8), inputs, np.uint8)
    with global_threads(itk.MultiThreaderBase, FIT_THREADS):
        method = itk.ElastixRegistrationMethod.New(fixed, moving)
        method.SetFixedMask(fixed_mask)
        method.SetMovingMask(moving_mask)
        for extra_fixed, extra_moving in extra_pairs:
            method.AddFixedImage(extra_fixed)
            method.AddMovingImage(extra_moving)
            method.AddFixedMask(fixed_mask)
            method.AddMovingMask(moving_mask)
        method.SetParameterObject(parameter_object)
        return moving, registered(method)


@dataclass(frozen=True)
class _Stopped:
    """How a failed Elastix run is told. ITK's exception says only "Internal
    elastix error: See elastix log", so every run keeps Elastix's log
    (*log_name*, in a folder of its own, removed after) and a failure is
    told by the log's last ``Description:``, without ITK's prefix and the
    object's address. *outside* is the one Elastix raises when fewer of the
    points it sampled in the fixed mask land inside the moving mask than
    ``RequiredRatioOfValidSamples`` (*required*, Elastix's default) asks;
    it is told with what a caller can change (*way_out*): two thin masks,
    a cortex-only piece fitted to the atlas cortex, lose that much overlap
    while a fit moves."""

    log_name: str = "elastix.log"
    description: str = r"^\s*Description:\s*(?:ITK ERROR:\s*)?(?:\w+\([0-9A-Fa-fx]+\):\s*)?(.+)$"
    outside: str = r"Too many samples map outside moving image buffer:\s*(\d+)\s*/\s*(\d+)"
    required: float = 0.25
    way_out: str = (
        "Elastix stopped: {found} of {wanted} points sampled in the section mask lay inside "
        "the atlas mask, under RequiredRatioOfValidSamples ({required:g}). Grow the atlas "
        "mask, start nearer (start=), or lower it in parameters="
    )


STOPPED = _Stopped()


def stopped_message(log: str, raised: str) -> str:
    """What a failed Elastix run says: its log's last error description
    (:class:`_Stopped`), or ITK's own text *raised* when the log has none."""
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
    """Run *method* (an ``ElastixRegistrationMethod`` with its images, masks
    and parameters set) and return its transform parameters; a run that fails
    raises ``RuntimeError`` with Elastix's own reason (:func:`stopped_message`)."""
    with TemporaryDirectory(prefix="langslice-elastix-") as scratch:
        method.SetLogToConsole(False)
        method.SetLogToFile(True)
        method.SetOutputDirectory(scratch)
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


def _parameter_maps(transform: ParameterObject) -> list[dict[str, list[str]]]:
    return [
        {
            key: list(transform.GetParameterMap(i)[key])
            for key in transform.GetParameterMap(i).keys()
        }
        for i in range(transform.GetNumberOfParameterMaps())
    ]


ELASTIX_AFFINE_RESOLUTIONS = 3


ELASTIX_AFFINE_ITERATIONS = 500


ELASTIX_PROCESSES = True


ELASTIX_POOL = "elastix"


def elastix_in_workers() -> bool:
    """Say whether Elastix fits run in worker processes.

    Returns
    -------
    bool
        True when :data:`ELASTIX_PROCESSES` is on and the cores hold more
        than one worker of :data:`FIT_THREADS` threads.
    """
    return ELASTIX_PROCESSES and cpu_cores() // FIT_THREADS > 1


TRANSFORMS = {
    "affine": "AffineTransform",
    "similarity": "SimilarityTransform",
    "rigid": "EulerTransform",
}


def parameter_values(value: Any) -> tuple[str, ...]:
    """One Elastix parameter's value as its map holds it: a string per
    entry, ``true``/``false`` for a bool, a list or tuple one entry each."""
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


def fit_elastix_affine(
    inputs: EngineInputs,
    parameters: Mapping[str, Any] | None = None,
    transform: str = "affine",
) -> AffineResult:
    """Run :func:`run_elastix_affine` in a kept Elastix worker process.

    Several sections fit at once from threads, each in a worker that loaded
    ITK once; without workers (one would do, or :data:`ELASTIX_PROCESSES` is
    off) the fit runs here, and so does a fit whose worker died. Either way
    the fit holds :data:`FIT_THREADS` slots of the machine's CPU queue while
    it runs (:func:`langslice.runtime.cores.cpu_turn`).

    Parameters
    ----------
    inputs
        The prepared fit's engine inputs.
    parameters
        Elastix parameter map entries set over LangSlice's own.
    transform
        ``affine``, ``similarity`` or ``rigid``.

    Returns
    -------
    AffineResult
        :func:`run_elastix_affine`'s result.
    """
    pool = None
    if elastix_in_workers():
        pool = kept_process_pool(ELASTIX_POOL, threads_each=FIT_THREADS)
    if pool is not None:
        try:
            return pool.submit(run_elastix_affine, inputs, parameters, transform).result()
        except BrokenProcessPool as exc:
            logger.warning("an Elastix worker failed (%s): fitting here", exc)
            drop_process_pool(ELASTIX_POOL, pool)
    with cpu_turn(FIT_THREADS):
        return run_elastix_affine(inputs, parameters, transform)


def run_elastix_affine(
    inputs: EngineInputs,
    parameters: Mapping[str, Any] | None = None,
    transform: str = "affine",
) -> AffineResult:
    """An Elastix affine (rotation, scales, shear, shift; a similarity or a
    rigid one with *transform*) starting at the identity, *parameters* set
    over LangSlice's parameter map.

    The identity is the placement the moving image was drawn at, so this is a
    local refinement of that placement, never a search from scratch
    (``AutomaticTransformInitialization`` off). The images, masks and edge
    channel are a deformable stain fit's; a fixed seed and thread count.
    Raises when Elastix
    fails or returns a non-finite or singular matrix.
    """
    import itk

    if transform not in TRANSFORMS:
        raise ValueError(f"transform is one of {list(TRANSFORMS)}; got {transform!r}")
    start = time.perf_counter()
    edges = inputs.fixed_edges is not None and inputs.moving_edges is not None
    terms = metric_terms(inputs)
    metrics = len(terms)
    parameter_object = itk.ParameterObject.New()
    pm = parameter_object.GetDefaultParameterMap("affine")
    pm["Transform"] = (TRANSFORMS[transform],)
    pm["AutomaticTransformInitialization"] = ("false",)
    pm["AutomaticScalesEstimation"] = ("true",)
    pm["Metric"] = tuple(name for name, _weight in terms)
    if metrics > 1:
        pm["Registration"] = ("MultiMetricMultiResolutionRegistration",)
        for k, (_name, weight) in enumerate(terms):
            pm[f"Metric{k}Weight"] = (repr(float(weight)),)
    for key in ("FixedImagePyramid", "MovingImagePyramid", "Interpolator"):
        pm[key] = (pm[key][0],) * metrics
    pm["ImageSampler"] = ("RandomCoordinate",) * metrics
    pm["NumberOfHistogramBins"] = (str(MUTUAL_INFORMATION_BINS),)
    pm["NumberOfResolutions"] = (str(ELASTIX_AFFINE_RESOLUTIONS),)
    pm["MaximumNumberOfIterations"] = (str(ELASTIX_AFFINE_ITERATIONS),)
    pm["NumberOfSpatialSamples"] = (str(ELASTIX_SPATIAL_SAMPLES),)
    pm["NewSamplesEveryIteration"] = ("true",)
    pm["RandomSeed"] = (str(RANDOM_SEED),)
    pm["ErodeMask"] = ("false",)
    pm["ErodeFixedMask"] = ("false",)
    pm["ErodeMovingMask"] = ("false",)
    pm["WriteResultImage"] = ("false",)
    held = with_parameters(pm, parameters)
    for key, value in held.items():
        pm[key] = value
    parameter_object.AddParameterMap(pm)
    requested = {key: list(value) for key, value in held.items()}
    _moving, registered = _elastix_register(inputs, parameter_object, paired_images(inputs))
    maps = _parameter_maps(registered)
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
    return AffineResult(
        matrix_mm=matrix,
        native_parameters={
            "requested": requested,
            "transform_parameter_maps": maps,
            "metric": ELASTIX_STAIN_METRIC
            if "Metric" not in (parameters or {})
            else held["Metric"][0],
            "edge_channel": edges,
            "threads": FIT_THREADS,
            "random_seed": RANDOM_SEED,
        },
        runtime_s=time.perf_counter() - start,
        engine_version=f"itk-elastix (itk {itk.__version__})",
    )


def _linear_part(kind: str, values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """The 2x2 linear part and the translation of an Elastix 2-D transform's
    parameters (``AffineTransform``: a b c d tx ty; ``SimilarityTransform``:
    scale angle tx ty; ``EulerTransform``: angle tx ty)."""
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
