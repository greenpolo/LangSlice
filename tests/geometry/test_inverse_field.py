"""The inverse of a displacement field: setting settled pixels aside gives what iterating every
pixel to the end gives, bit for bit, on a smooth field and on one that folds.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional

from langslice.core.geometry.inversion import FIXED_POINT, invert_normalized

SIZE = (160, 120)


def _field(torn: bool) -> torch.Tensor:
    width, height = SIZE
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    field_px = np.stack([4 * np.sin(x / 25), 4 * np.cos(y / 30)], axis=-1)
    if torn:
        field_px[40:80, 60:] += 9.0
    return torch.from_numpy(field_px * np.array([2 / (width - 1), 2 / (height - 1)], np.float32))[
        None
    ]


def _every_pixel_to_the_end(displacement: torch.Tensor) -> tuple[torch.Tensor, int]:
    """The plain iteration over the whole grid, and the steps it took."""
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
    displacement = _field(torn)
    expected, steps = _every_pixel_to_the_end(displacement)
    assert (steps == FIXED_POINT.max_iterations) is torn
    assert torch.equal(invert_normalized(displacement, -displacement, SIZE), expected)
