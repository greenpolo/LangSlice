"""A FireANTs loss of its own still leaves out what the masks exclude."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import FixedGrid, RegistrationInputs
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import FireantsSyNRegistration, StainPreparation
from langslice.engines._fireants.engine import _batched, import_fireants
from tests.deformable_synthetic import (
    ATLAS_TO_SECTION,
    SECTION_MM_PER_PX,
    SMOOTH_FIELD,
    SyntheticAtlas,
    placement,
    render_section,
)


def test_a_loss_of_fireants_own_sees_the_masked_pixels_as_zero() -> None:
    torch = import_fireants()
    image = np.full((6, 8, 1), 0.5, dtype=np.float32)
    mask = np.zeros((6, 8), dtype=bool)
    mask[:, :4] = True
    grid = FixedGrid(
        fixed=image,
        moving=image,
        fixed_mask=mask,
        moving_mask=mask,
        weights=(1.0,),
        spacing=(0.1, 0.1),
        origin=(0.0, 0.0),
        initial=AffineTransform.identity(2),
    )
    ours = _batched(torch, grid, image, mask, "cpu")
    theirs = _batched(torch, grid, image, mask, "cpu", mask_channel=False)
    assert ours().shape[1] == 2
    seen = theirs()[0, 0].cpu().numpy()
    assert theirs().shape[1] == 1
    assert np.allclose(seen[:, :4], 0.5)
    assert np.allclose(seen[:, 4:], 0.0)


def _prepared() -> RegistrationInputs:
    """The synthetic section and atlas plane through the stain-fit preparation."""
    atlas = SyntheticAtlas()
    drawn, _ = render_section(atlas, SMOOTH_FIELD(), seed=0)
    planes = placement().on(atlas)
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    on_um = homogeneous(to_um[:, :2], to_um[:, 2])
    gray = np.asarray(drawn.convert("L"), dtype=np.float32)
    step = SECTION_MM_PER_PX
    initial = (
        AffineTransform(on_um)
        @ AffineTransform(np.linalg.inv(ATLAS_TO_SECTION))
        @ AffineTransform(np.diag([1.0 / step, 1.0 / step, 1.0]))
    )
    return StainPreparation(spacing_um=40.0)(
        RegistrationInputs(
            fixed=Image.from_spacing(gray, (step, step)),
            moving=Image(np.asarray(planes.sample("template")), on_um),
            initial_transform=initial,
            labels=Image(np.asarray(planes.sample("annotation")), on_um),
        )
    )


def _fit_with_noise_outside_the_masks(seed: int) -> np.ndarray:
    inputs = _prepared()
    fixed_mask = np.asarray(inputs.fixed_mask, dtype=bool)
    moving_mask = np.asarray(inputs.moving_mask, dtype=bool)
    rows, cols = fixed_mask.shape
    left_out = np.zeros((rows, cols), dtype=bool)
    left_out[:, : cols // 4] = True
    fixed_mask &= ~left_out
    moving_mask &= ~left_out
    fixed, moving = np.asarray(inputs.fixed.array), np.asarray(inputs.moving.array)
    noise = np.random.default_rng(seed).uniform(0.0, 1.0, (2, *fixed.shape)).astype(np.float32)
    method = FireantsSyNRegistration(iterations=(80, 50, 25), options={"loss_type": "mse"})
    result = method.register(
        inputs.fixed.with_array(np.where(fixed_mask[..., None], fixed, noise[0])),
        inputs.moving.with_array(np.where(moving_mask[..., None], moving, noise[1])),
        initial_transform=inputs.initial_transform,
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
    )
    step = result.transform
    points = inputs.fixed.index_to_physical(inputs.fixed.index_grid())
    return np.asarray(step.transform_points(points))


@pytest.mark.slow
def test_pixels_outside_the_masks_cannot_change_a_fit_with_a_loss_of_fireants_own() -> None:
    first = _fit_with_noise_outside_the_masks(1)
    second = _fit_with_noise_outside_the_masks(2)
    assert np.allclose(first, second, atol=1e-6)
