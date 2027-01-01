"""FireANTs' losses: one of FireANTs' own still leaves out what the masks exclude, and
LangSlice's mutual information sees alignment whatever the images' ranges."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import resampled
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import FireantsSyNRegistration
from langslice.engines.fireants import _channel_loss, import_fireants
from tests.allen_slab import (
    PIXELS_TO_PLANE,
    SECTION_MM_PER_PX,
    SMOOTH_FIELD,
    AllenSlab,
    placement,
    render_section,
)


def _information_loss(moving: np.ndarray, fixed: np.ndarray) -> float:
    """LangSlice's mutual information term of *moving* against *fixed*, every pixel compared."""
    import_fireants()
    import torch

    loss = _channel_loss([("mutual_information", 1.0)], 5)
    mask = torch.ones((1, 1, *fixed.shape))
    pred = torch.cat([torch.from_numpy(moving[None, None].astype(np.float32)), mask], 1)
    target = torch.cat([torch.from_numpy(fixed[None, None].astype(np.float32)), mask], 1)
    return float(loss(pred, target))


def test_mutual_information_sees_alignment_when_the_images_have_different_ranges() -> None:
    """A section of 0..255 beside an atlas image of 0..25666: FireANTs' own loss divided both by
    25666 and measured -0.0005 aligned, -0.00005 shifted."""
    noise = np.random.default_rng(0).uniform(0.0, 1.0, (64, 64)).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3.0)
    fixed = (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 255.0
    moving = 25666.0 * (1.0 - fixed / 255.0) ** 2
    aligned = _information_loss(moving, fixed)
    assert aligned < -1.0 and _information_loss(np.roll(moving, 9, axis=1), fixed) - aligned > 1.0
    assert _information_loss(moving / 25666.0, fixed / 255.0) == pytest.approx(aligned, abs=1e-4)


def _prepared() -> tuple[Image, Image]:
    """The slab section at 40 um and the atlas plane read onto its grid through the placement."""
    atlas = AllenSlab()
    drawn, _ = render_section(atlas, SMOOTH_FIELD(), seed=0)
    planes = placement().on(atlas)
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    on_um = homogeneous(to_um[:, :2], to_um[:, 2])
    gray = np.asarray(drawn.convert("L"), dtype=np.float32) / 255.0
    step = SECTION_MM_PER_PX
    to_pixels = AffineTransform(np.diag([1.0 / step, 1.0 / step, 1.0]))
    initial = AffineTransform(on_um) @ AffineTransform(PIXELS_TO_PLANE) @ to_pixels
    factor = max(1, round(0.04 / step))
    shape = (gray.shape[1] // factor, gray.shape[0] // factor)
    small = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA)
    fixed = Image.from_spacing(small, (step * factor, step * factor))
    template = Image(np.asarray(planes.sample("template"), np.float32), on_um)
    moving = resampled(template, initial, fixed)
    return fixed, fixed.with_array(moving / max(float(moving.max()), 1e-6))


def _fit_with_noise_outside_the_masks(seed: int) -> np.ndarray:
    fixed_image, moving_image = _prepared()
    rows, cols = fixed_image.shape[:2]
    kept = np.ones((rows, cols), dtype=bool)
    kept[:, : cols // 4] = False
    fixed, moving = np.asarray(fixed_image.array), np.asarray(moving_image.array)
    noise = np.random.default_rng(seed).uniform(0.0, 1.0, (2, *fixed.shape)).astype(np.float32)
    method = FireantsSyNRegistration(iterations=(80, 50, 25), options={"loss_type": "mse"})
    result = method.register(
        fixed_image.with_array(np.where(kept, fixed, noise[0])),
        moving_image.with_array(np.where(kept, moving, noise[1])),
        fixed_mask=kept,
        moving_mask=kept,
    )
    return np.asarray(
        result.transform.transform_points(fixed_image.index_to_physical(fixed_image.index_grid()))
    )


@pytest.mark.slow
def test_pixels_outside_the_masks_cannot_change_a_fit_with_a_loss_of_fireants_own() -> None:
    assert np.allclose(
        _fit_with_noise_outside_the_masks(1), _fit_with_noise_outside_the_masks(2), atol=1e-6
    )
