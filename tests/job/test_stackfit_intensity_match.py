"""``stackfit.losses``' intensity match: exact for a gain and an offset, and for a square
with ``order=2``."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from langslice.engines import stackfit
from tests.allen_plates import FOLDER

PLATE = "s226.jpg"


def _plate(height: int, width: int) -> torch.Tensor:
    """``(1, 1, H, W)``: a real Nissl plate of the Allen Reference Atlas
    (``tests/data/allen``), its stain as brightness on a dark slide."""
    grey = Image.open(FOLDER / PLATE).convert("L").resize((width, height), Image.Resampling.BOX)
    return torch.from_numpy(1.0 - np.asarray(grey, dtype=np.float32) / 255.0)[None, None]


def test_the_intensity_match_is_exact_for_a_gain_and_an_offset() -> None:
    moving = _plate(59, 80).repeat(2, 1, 1, 1)
    fixed = torch.cat([2.0 * moving[:1] + 0.3, 0.1 - 0.5 * moving[1:]])
    weight = torch.ones_like(fixed)
    matched = stackfit.losses.intensity_matched(moving, fixed, weight)
    assert torch.allclose(matched, fixed, atol=1e-3)
    assert float(stackfit.losses.mean_squares(matched, fixed, weight).max()) < 1e-6
    curved = moving.square() + 0.2
    assert (
        float(
            stackfit.losses.mean_squares(
                stackfit.losses.intensity_matched(moving, curved, weight, order=2), curved, weight
            ).max()
        )
        < 1e-6
    )
