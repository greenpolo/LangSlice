"""FireANTs' losses: LangSlice's mutual information aligns a section of 0..255 with an atlas image
of 0..25666 (FireANTs' own divided both by 25666 and barely told aligned from shifted), and a loss
of FireANTs' own still leaves out what the masks exclude."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from langslice.core.geometry.image import Image
from langslice.engines import FireantsSyNRegistration

SPACING_MM = 0.05
SHIFT_PX = 2


def pair(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A smooth 0..255 image and the same shifted right by :data:`SHIFT_PX`."""
    noise = np.random.default_rng(seed).uniform(0.0, 1.0, (64, 64)).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3.0)
    fixed = (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 255.0
    return fixed, np.roll(fixed, SHIFT_PX, axis=1)


def moved_px(
    method: FireantsSyNRegistration, fixed: np.ndarray, moving: np.ndarray, **slots: object
) -> np.ndarray:
    """Each fixed pixel's displacement under *method*'s fit, in pixels."""
    image = Image.from_spacing(fixed, (SPACING_MM, SPACING_MM))
    result = method.register(image, image.with_array(moving.astype(np.float32)), **slots)
    points = image.index_to_physical(image.index_grid())
    return (np.asarray(result.transform.transform_points(points)) - points) / SPACING_MM


def test_mutual_information_aligns_images_whatever_their_ranges() -> None:
    fixed, moving = pair()
    atlas = 25666.0 * (1.0 - moving / 255.0) ** 2
    method = FireantsSyNRegistration(iterations=(10, 5), smoothness_um=150.0)
    found = moved_px(method, fixed, atlas, metric="mutual_information")
    assert np.median(found.reshape(-1, 2), axis=0) == pytest.approx([SHIFT_PX, 0.0], abs=0.3)


def test_pixels_outside_the_masks_cannot_change_a_fit_with_a_loss_of_fireants_own() -> None:
    fixed, moving = pair()
    kept = np.ones(fixed.shape, dtype=bool)
    kept[:, : fixed.shape[1] // 4] = False
    method = FireantsSyNRegistration(iterations=(80, 50, 25), options={"loss_type": "mse"})
    fits = []
    for seed in (1, 2):
        noise = np.random.default_rng(seed).uniform(0.0, 255.0, (2, *fixed.shape))
        fits.append(
            moved_px(
                method,
                np.where(kept, fixed, noise[0]).astype(np.float32),
                np.where(kept, moving, noise[1]),
                fixed_mask=kept,
                moving_mask=kept,
            )
        )
    assert np.allclose(fits[0], fits[1], atol=1e-4)
    assert np.abs(fits[0]).max() > 0.5
