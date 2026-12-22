"""Elastix's corresponding points: a script's own point pairs pull an Elastix fit beside its
image metric (``CorrespondingPointsEuclideanDistanceMetric``), as STalign's landmarks pull an
LDDMM fit.

The fixed image is a smooth texture and the moving image the same texture shifted 0.4 mm right
and 0.3 mm up; the points say the move is 0.5 mm left and 0.6 mm down, and a fit with them
follows the points.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import ndimage

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import ElastixAffineRegistration, ElastixBSplineRegistration

STEP_MM = 0.05
IMAGE_SHIFT = np.array([0.4, -0.3])
POINTS_SHIFT = np.array([-0.5, 0.6])


def _pair(channels: int) -> tuple[Image, Image, np.ndarray]:
    texture = ndimage.gaussian_filter(np.random.default_rng(0).normal(size=(160, 200)), 4)
    moved = ndimage.shift(texture, (IMAGE_SHIFT[1] / STEP_MM, IMAGE_SHIFT[0] / STEP_MM), order=1)

    def image(values: np.ndarray) -> Image:
        held = values if channels == 1 else np.stack([values] * channels, axis=-1)
        return Image.from_spacing(held.astype(np.float32), (STEP_MM, STEP_MM), (0.0, 0.0))

    points = np.random.default_rng(1).uniform(1.0, 8.0, (6, 2))
    return image(texture), image(moved), points


def _shift(result: Any, points: np.ndarray) -> np.ndarray:
    return (result.transform.transform_points(points) - points).mean(axis=0)


@pytest.mark.parametrize("channels", [1, 2])
def test_corresponding_points_pull_the_affine_from_where_the_images_put_it(channels: int) -> None:
    fixed, moving, points = _pair(channels)
    alone = ElastixAffineRegistration(transform="rigid").register(fixed, moving)
    assert np.allclose(_shift(alone, points), IMAGE_SHIFT, atol=0.02)

    method = ElastixAffineRegistration(
        transform="rigid", fixed_points=points, moving_points=points + POINTS_SHIFT
    )
    pulled = method.register(fixed, moving)
    assert np.allclose(_shift(pulled, points), POINTS_SHIFT, atol=0.02)
    assert pulled.parameters["corresponding_points"] == len(points)
    assert "CorrespondingPointsEuclideanDistanceMetric" in pulled.parameters["metrics"]


def test_moving_points_are_read_through_the_initial_transform() -> None:
    fixed, moving, points = _pair(1)
    start = AffineTransform(np.array([[1.0, 0.0, 0.1], [0.0, 1.0, 0.05], [0.0, 0.0, 1.0]]))
    method = ElastixAffineRegistration(
        transform="rigid", fixed_points=points, moving_points=points + POINTS_SHIFT
    )
    pulled = method.register(fixed, moving, initial_transform=start)
    assert np.allclose(_shift(pulled, points), POINTS_SHIFT, atol=0.02)


@pytest.mark.parametrize("channels", [1, 2])
def test_corresponding_points_pull_the_b_spline(channels: int) -> None:
    fixed, moving, points = _pair(channels)
    method = ElastixBSplineRegistration(
        iterations=200, fixed_points=points, moving_points=points + POINTS_SHIFT, points_weight=5.0
    )
    pulled = method.register(fixed, moving)
    assert np.allclose(_shift(pulled, points), POINTS_SHIFT, atol=0.05)


def test_points_without_their_other_ends_are_refused() -> None:
    fixed, moving, points = _pair(1)
    for method in (
        ElastixAffineRegistration(fixed_points=points),
        ElastixAffineRegistration(fixed_points=points, moving_points=points[:3]),
        ElastixBSplineRegistration(fixed_points=points[:, :1], moving_points=points),
    ):
        with pytest.raises(ValueError, match="fixed_points"):
            method.register(fixed, moving)
