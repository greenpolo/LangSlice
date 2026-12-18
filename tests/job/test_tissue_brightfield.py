"""The tissue cut of a brightfield slide keeps pale tissue, dense black stain
and pieces cut close to the picture's border, and leaves the glass out."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from langslice.core.sections.tissue import tissue_alpha


def test_pale_dense_and_border_pieces_are_tissue_and_glass_is_not() -> None:
    picture = np.full((300, 240), 245, np.uint8)
    cv2.ellipse(picture, (120, 110), (90, 70), 0, 0, 360, 200, -1)
    cv2.ellipse(picture, (100, 110), (30, 20), 0, 0, 360, 225, -1)
    cv2.circle(picture, (170, 150), 14, 0, -1)
    cv2.rectangle(picture, (60, 215), (180, 299), 190, -1)
    rng = np.random.default_rng(0)
    grain = rng.normal(0, 2.0, picture.shape)
    noisy = np.clip(picture.astype(np.float64) + grain, 0, 255).astype(np.uint8)
    weight = tissue_alpha(Image.fromarray(np.stack([noisy] * 3, axis=-1)))
    tissue = weight > 0.5
    pale = np.zeros_like(tissue)
    cv2.ellipse(pale.view(np.uint8), (100, 110), (24, 14), 0, 0, 360, 1, -1)
    assert tissue[pale].mean() > 0.95
    assert tissue[145:156, 165:176].all()
    assert tissue[230:290, 80:160].mean() > 0.95
    assert not tissue[5:30, 5:30].any()
    assert not tissue[200:210, 5:40].any()
