"""Atlas label warps keep every id exactly: Allen's ids reach past 2**24, where a
float32 warp rounds them to a neighbouring, wrong id."""

from __future__ import annotations

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, resample

LARGE_ALLEN_IDS = (614454277, 312782574, 484682508, 2**32 - 1)


def test_a_nearest_resample_keeps_ids_past_float32_precision() -> None:
    labels = np.zeros((12, 16), dtype=np.uint32)
    for k, label in enumerate(LARGE_ALLEN_IDS):
        labels[2 * k : 2 * k + 2, 3:9] = label
    shifted = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    moved = resample(
        Image(labels, np.eye(3)), AffineTransform(shifted), Image.grid((12, 16), np.eye(3)), order=0
    ).array
    assert moved.dtype == np.uint32
    assert set(np.unique(moved)) <= {0, *LARGE_ALLEN_IDS}
    assert set(LARGE_ALLEN_IDS) <= set(np.unique(moved))
