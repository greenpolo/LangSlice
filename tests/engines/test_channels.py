"""Images of several channels: ``register``'s *fixed* and *moving* stacked channels last, what a
method of the caller's sees of them, and that FireANTs and Elastix fit on a channel where the
first holds nothing to fit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    FixedGrid,
    RegistrationResult,
    after_initial,
    on_fixed_grid,
)
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines.elastix import _metric_names
from tests.registration_calls import elastix, registered
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"
BUMP = (90, 96)


class Still:
    """A method of the test's own that records what it is handed and moves nothing."""

    parallel_fits = 1

    def __init__(self) -> None:
        self.seen: list[tuple[FixedGrid, Any, Any]] = []

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Any = None,
        fixed_mask: Any = None,
        moving_mask: Any = None,
        metric: Any = None,
        weights: Any = None,
    ) -> RegistrationResult:
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
        )
        self.seen.append((grid, metric, weights))
        return RegistrationResult(
            after_initial(initial_transform, AffineTransform.identity(2)), "Still"
        )


def _flat_first(job: Any, section: Any) -> tuple[np.ndarray, np.ndarray]:
    """The section image and the atlas plane each after a flat channel, channels last."""
    fixed = np.asarray(section.image("preprocessed").array, np.float32)
    moving = np.asarray(job.atlas.reslice(section.slice_plane, "nissl").array, np.float32)
    return (
        np.stack([np.full_like(fixed, 128.0), fixed], -1),
        np.stack([np.full_like(moving, 0.5), moving], -1),
    )


def test_a_method_sees_each_channel_with_its_weight_and_metric() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        painted = np.zeros((height, width), np.float32)
        painted[:, : width // 2] = 1.0
        plane = np.asarray(job.atlas.reslice(section.slice_plane, "nissl").array, np.float32)
        still = Still()
        made = engines.register(
            section,
            still,
            fixed=np.stack([np.asarray(section.image("preprocessed").array), painted], -1),
            moving=np.stack([plane, plane], -1),
            weights=[1.0, 2.0],
            metric=["mutual_information", "mean_squares"],
        )
        assert len(made) == 1 and not made.failed, made.failed
        grid, metric, weights = still.seen[0]
        assert grid.channels == 2
        assert np.array_equal(grid.fixed[..., 1], painted)
        assert np.array_equal(grid.moving[..., 1], grid.moving[..., 0])
        assert tuple(weights) == (1.0, 2.0)
        assert tuple(metric) == ("mutual_information", "mean_squares")


@pytest.mark.slow
def test_elastix_and_fireants_fit_a_channel_where_the_first_is_flat() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        native = section.native_xy()
        fixed, moving = _flat_first(job, section)
        flat: dict[str, Any] = {"fixed": fixed[..., 0], "moving": moving[..., 0]}
        paired: dict[str, Any] = {"fixed": fixed, "moving": moving}
        bspline = engines.ElastixBSplineRegistration(parameters={"MaximumNumberOfIterations": 20})
        coarse: dict[str, Any] = {"edges": False, "spacing_um": 40.0}

        alone = registered(section, bspline, **coarse, **flat)
        both = registered(section, bspline, **coarse, **paired)
        assert not alone.failed and not both.failed, (alone.failed, both.failed)
        assert np.allclose((alone[0].map - native)[BUMP], 0.0, atol=0.05)
        assert (both[0].map - native)[BUMP] == pytest.approx([1.8, 0.6], abs=0.5)

        syn = engines.FireantsSyNRegistration(iterations=(80, 50, 25))
        alone = registered(section, syn, **coarse, **flat)
        both = registered(section, syn, **coarse, **paired)
        assert not alone.failed and not both.failed, (alone.failed, both.failed)
        assert np.allclose((alone[0].map - native)[BUMP], 0.0, atol=0.05)
        assert (both[0].map - native)[BUMP][0] > 0.3


@pytest.mark.slow
def test_the_elastix_affine_fits_a_channel_by_its_own_metric_where_the_first_is_flat() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        fixed, moving = _flat_first(job, section)
        moved = section.fixed_to_moving.copy()
        moved[:, 2] += [3.0, 0.0]
        start: dict[str, Any] = {"edges": False, "initial_transform": section.transform_from(moved)}

        def shift(**options: Any) -> np.ndarray:
            made = elastix(section, **start, **options)
            assert len(made) == 1 and not made.failed, made.failed
            return made[0].matrix[:, 2] - section.fixed_to_moving[:, 2]

        assert shift(fixed=fixed[..., 0], moving=moving[..., 0]) == pytest.approx(
            [3.0, 0.0], abs=0.05
        )
        assert shift(fixed=fixed, moving=moving, weights=[1.0, 0.5]) == pytest.approx(
            [0.0, 0.0], abs=0.3
        )
        squares = elastix(
            section,
            **start,
            fixed=fixed,
            moving=moving,
            metric=["mutual_information", "mean_squares"],
        )
        assert len(squares) == 1 and not squares.failed, squares.failed
        named = _metric_names(["mutual_information", "mean_squares"], 2)
        assert named == ("AdvancedMattesMutualInformation", "AdvancedMeanSquares")
