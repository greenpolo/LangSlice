"""Elastix's B-spline deformation as a script calls it: ``elastix_warp``.

The fit is :func:`langslice.engines.custom` with :func:`bspline_solver`: the
section and the placed atlas prepared as every LangSlice fit prepares them,
Elastix's B-spline on that pair (mutual information plus a bending energy
penalty, any parameter of the map the caller's), and its displacement read
back with transformix.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.fits.deformable.building import EngineResult
from langslice.core.plain import plain_numbers
from langslice.engines._elastix.engine import (
    CHANNEL_METRICS,
    ELASTIX_METRIC,
    ELASTIX_SPATIAL_SAMPLES,
    registered,
    with_parameters,
)
from langslice.engines._shared.stain import FIT_THREADS, MUTUAL_INFORMATION_BINS, RANDOM_SEED
from langslice.runtime.cores import cpu_turn
from langslice.runtime.machine import global_threads

if TYPE_CHECKING:
    from langslice.engines._shared.pair import FitPair
    from langslice.library.proposals import Proposals

BSPLINE_GRID_UM = 400.0
BSPLINE_BENDING = 1.0
BSPLINE_RESOLUTIONS = 3
BSPLINE_ITERATIONS = 500


def bspline_solver(
    *,
    grid_um: float = BSPLINE_GRID_UM,
    bending: float = BSPLINE_BENDING,
    parameters: Mapping[str, Any] | None = None,
) -> Callable[[FitPair], EngineResult]:
    """A solver for :func:`langslice.engines.custom`: Elastix's B-spline with
    control points every *grid_um* micrometres of tissue, mutual information
    plus the pair's channels (each by its own metric and weight) plus
    *bending* times the bending energy penalty, *parameters* set over the
    map. With channels, every metric has its image pair, the penalty the
    first pair again."""

    def solve(pair: FitPair) -> EngineResult:
        import itk

        from langslice.core.fits.deformable.inversion import invert_px

        began = time.perf_counter()

        def image(array: np.ndarray, pixel: type[np.generic] = np.float32) -> Any:
            held = itk.image_from_array(np.ascontiguousarray(array, dtype=pixel))
            held.SetSpacing([float(v) for v in pair.spacing_mm])
            held.SetOrigin([float(v) for v in pair.origin_mm])
            return held

        terms = [
            (ELASTIX_METRIC, 1.0),
            *(
                (CHANNEL_METRICS[channel.metric or "mutual_information"], float(channel.weight))
                for channel in pair.channels
            ),
            ("TransformBendingEnergyPenalty", float(bending)),
        ]
        parameter_object = itk.ParameterObject.New()
        pm = parameter_object.GetDefaultParameterMap("bspline")
        pm["Registration"] = ("MultiMetricMultiResolutionRegistration",)
        pm["Metric"] = tuple(name for name, _weight in terms)
        for k, (_name, weight) in enumerate(terms):
            pm[f"Metric{k}Weight"] = (repr(weight),)
        if pair.channels:
            for key in ("FixedImagePyramid", "MovingImagePyramid", "Interpolator"):
                pm[key] = (pm[key][0],) * len(terms)
        pm["FinalGridSpacingInPhysicalUnits"] = (repr(float(grid_um) / 1000.0),)
        pm["NumberOfResolutions"] = (str(BSPLINE_RESOLUTIONS),)
        pm["MaximumNumberOfIterations"] = (str(BSPLINE_ITERATIONS),)
        pm["NumberOfHistogramBins"] = (str(MUTUAL_INFORMATION_BINS),)
        pm["NumberOfSpatialSamples"] = (str(ELASTIX_SPATIAL_SAMPLES),)
        pm["ImageSampler"] = ("RandomCoordinate",) * (len(terms) if pair.channels else 1)
        pm["NewSamplesEveryIteration"] = ("true",)
        pm["RandomSeed"] = (str(RANDOM_SEED),)
        pm["ErodeMask"] = ("false",)
        pm["WriteResultImage"] = ("false",)
        held = with_parameters(pm, parameters)
        if "GridSpacingSchedule" not in (parameters or {}):
            levels = int(held["NumberOfResolutions"][0])
            held["GridSpacingSchedule"] = tuple(
                repr(float(2 ** (levels - 1 - level))) for level in range(levels)
            )
        for key, value in held.items():
            pm[key] = value
        parameter_object.AddParameterMap(pm)
        with cpu_turn(FIT_THREADS), global_threads(itk.MultiThreaderBase, FIT_THREADS):
            fixed, moving = image(pair.fixed), image(pair.moving)
            method = itk.ElastixRegistrationMethod.New(fixed, moving)
            method.SetFixedMask(image(pair.fixed_mask.astype(np.uint8), np.uint8))
            method.SetMovingMask(image(pair.moving_mask.astype(np.uint8), np.uint8))
            if pair.channels:
                fixed_mask = image(pair.fixed_mask.astype(np.uint8), np.uint8)
                moving_mask = image(pair.moving_mask.astype(np.uint8), np.uint8)
                for channel_fixed, channel_moving in (
                    *((channel.fixed, channel.moving) for channel in pair.channels),
                    (pair.fixed, pair.moving),
                ):
                    method.AddFixedImage(image(channel_fixed))
                    method.AddMovingImage(image(channel_moving))
                    method.AddFixedMask(fixed_mask)
                    method.AddMovingMask(moving_mask)
            method.SetParameterObject(parameter_object)
            transform = registered(method)
            with TemporaryDirectory(prefix="langslice-transformix-") as scratch:
                field = np.asarray(
                    itk.transformix_deformation_field(moving, transform, output_directory=scratch),
                    dtype=np.float32,
                )
        spacing = np.asarray(pair.spacing_mm, dtype=np.float32)
        inverse = invert_px(field / spacing, -field / spacing) * spacing
        return EngineResult(
            field_mm=np.ascontiguousarray(field),
            inverse_field_mm=np.ascontiguousarray(inverse, dtype=np.float32),
            inverse_source="inverted",
            native_parameters={
                "requested": {key: list(value) for key, value in held.items()},
                "threads": FIT_THREADS,
                "random_seed": RANDOM_SEED,
            },
            runtime_s=time.perf_counter() - began,
            engine_version=f"itk-elastix (itk {itk.__version__})",
        )

    return solve


@plain_numbers
def elastix_warp(
    sections: Any,
    *,
    grid_um: float = BSPLINE_GRID_UM,
    bending: float = BSPLINE_BENDING,
    parameters: Mapping[str, Any] | None = None,
    start: str = "linear",
    mask: Any = None,
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    marked: bool = True,
    detail: str = "standard",
    channels: Any = None,
) -> Proposals:
    """Elastix's B-spline deformation of each section at its written
    placement, as deformation proposals not written, on the CPU: control
    points every *grid_um* micrometres of tissue, mutual information plus
    *bending* times the bending energy penalty, any key of Elastix's
    parameter map set with *parameters* (``{"Metric0Weight": 1,
    "MaximumNumberOfIterations": [800, 400, 200]}``). *start* ``current``
    fits on top of the deformation the section holds. *channels* adds pairs
    of images compared besides the first, each one more metric at its weight
    (:func:`langslice.engines.elastix`). The rest are
    :func:`langslice.engines.custom`'s."""
    from langslice.engines._custom.api import custom

    return custom(
        sections,
        bspline_solver(grid_um=grid_um, bending=bending, parameters=parameters),
        kind="deformation",
        name="elastix_bspline",
        start=start,
        mask=mask,
        atlas_mask=atlas_mask,
        restrict_to=restrict_to,
        exclude=exclude,
        section_image=section_image,
        atlas_image=atlas_image,
        edges=False,
        marked=marked,
        detail=detail,
        channels=channels,
    )
