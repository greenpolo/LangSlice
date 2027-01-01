"""Landmarks inside Elastix's B-spline and FireANTs' SyN pull a section point onto its atlas
point and leave the tissue far from it where the images put it; FireANTs adds a loss of the
caller's on the images' channels, and refuses both with a loss type of FireANTs' own."""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import Landmarks, RegistrationMethod
from langslice.engines import ElastixBSplineRegistration, FireantsSyNRegistration

SPACING_MM = 0.05
SIZE_PX = 96
POINT_MM = np.array([[2.4, 2.4]])
TARGET_MM = np.array([[2.7, 2.2]])
FAR_MM = np.array([[0.5, 0.5]])
QUICK_SYN = FireantsSyNRegistration(iterations=(60, 40, 20))


def pair() -> tuple[Image, Image]:
    """A smooth 0..1 image as both the fixed and the moving image."""
    noise = np.random.default_rng(0).uniform(0.0, 1.0, (SIZE_PX, SIZE_PX)).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3.0)
    scaled = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    fixed = Image.from_spacing(scaled, (SPACING_MM, SPACING_MM))
    return fixed, fixed.with_array(scaled.copy())


@pytest.mark.parametrize("method", [ElastixBSplineRegistration(), QUICK_SYN])
def test_a_landmark_lands_on_its_target_and_far_tissue_stays(method: RegistrationMethod) -> None:
    fixed, moving = pair()
    landmarks = Landmarks(POINT_MM, TARGET_MM, np.array([3.0]))
    result = method.register(fixed, moving, landmarks=landmarks)
    landed = result.transform.transform_points(POINT_MM)
    assert np.linalg.norm(landed - TARGET_MM) < 0.03
    assert np.linalg.norm(result.transform.transform_points(FAR_MM) - FAR_MM) < 0.02


def test_fireants_adds_a_loss_of_the_callers_on_the_image_channels() -> None:
    fixed, moving = pair()
    seen: list[tuple[int, ...]] = []

    def nothing(moved: object, target: object, mask: object) -> object:
        import torch

        assert isinstance(moved, torch.Tensor) and isinstance(mask, torch.Tensor)
        seen.append(tuple(moved.shape))
        return moved.new_zeros(())

    landmarks = Landmarks(POINT_MM, TARGET_MM, np.array([3.0]))
    plain = QUICK_SYN.register(fixed, moving, landmarks=landmarks)
    added = dataclasses.replace(QUICK_SYN, loss=nothing).register(
        fixed, moving, landmarks=landmarks
    )
    assert seen and all(shape[:2] == (1, 1) for shape in seen)
    assert np.allclose(
        plain.transform.transform_points(POINT_MM),
        added.transform.transform_points(POINT_MM),
        atol=1e-4,
    )


def test_landmarks_need_fireants_to_keep_langslices_loss() -> None:
    fixed, moving = pair()
    method = dataclasses.replace(QUICK_SYN, options={"loss_type": "mse"})
    with pytest.raises(ValueError, match="own loss"):
        method.register(fixed, moving, landmarks=Landmarks(POINT_MM, TARGET_MM, np.array([1.0])))
