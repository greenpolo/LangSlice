"""Field arithmetic done the fast way gives what the plain way gives, bit for bit: the Jacobian
determinant and the displacement a band of rows at a time, and the inverse of a displacement
field with settled pixels set aside, on a smooth field and on one that folds."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional

from langslice.core.geometry import bands
from langslice.core.geometry.inversion import FIXED_POINT, invert_normalized
from langslice.core.stack.deformable_record import displacement_in, jacobian_determinant

SIZE = (80, 60)


@pytest.mark.parametrize("height", [2, 3, 7, 61])
def test_the_jacobian_and_the_displacement_have_no_seams_between_bands(
    height: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bands, "BANDS", type(bands.BANDS)(least_pixels=1))
    field_mm = np.random.default_rng(height).normal(size=(height, 40, 2)).astype(np.float32)
    u, v = (field_mm[..., k].astype(np.float64) / 0.02 for k in range(2))
    (du_dy, du_dx), (dv_dy, dv_dx) = np.gradient(u), np.gradient(v)
    whole = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
    assert np.array_equal(jacobian_determinant(field_mm, 0.02), whole)
    footprint = field_mm[..., 0] > 0
    moved = np.linalg.norm(field_mm, axis=-1)[footprint]
    assert np.array_equal(displacement_in(field_mm, footprint), moved)


def every_pixel_to_the_end(displacement: torch.Tensor) -> tuple[torch.Tensor, int]:
    """The plain fixed-point iteration over the whole grid, and the steps it took."""
    width, height = SIZE
    to_px = torch.tensor([(width - 1) / 2.0, (height - 1) / 2.0])
    u = displacement.permute(0, 3, 1, 2)
    base = functional.affine_grid(torch.eye(2, 3)[None], list(u.shape), align_corners=True)
    v = -displacement
    for count in range(1, FIXED_POINT.max_iterations + 1):
        read = functional.grid_sample(
            u, base + v, mode="bilinear", padding_mode="border", align_corners=True
        )
        step = FIXED_POINT.relaxation * (-read.permute(0, 2, 3, 1) - v)
        v += step
        if float((step.abs() * to_px).max()) < FIXED_POINT.tolerance_px:
            return v, count
    return v, FIXED_POINT.max_iterations


@pytest.mark.parametrize("torn", [False, True])
def test_the_inverse_is_what_iterating_every_pixel_gives(torn: bool) -> None:
    width, height = SIZE
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    field_px = np.stack([4 * np.sin(x / 25), 4 * np.cos(y / 30)], axis=-1)
    if torn:
        field_px[20:40, 30:] += 9.0
    to_unit = np.array([2 / (width - 1), 2 / (height - 1)], np.float32)
    displacement = torch.from_numpy(field_px * to_unit)[None]
    expected, steps = every_pixel_to_the_end(displacement)
    assert (steps == FIXED_POINT.max_iterations) is torn
    assert torch.equal(invert_normalized(displacement, -displacement, SIZE), expected)
