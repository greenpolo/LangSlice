"""Where the synthetic sections really sit: the native atlas pixel under each
pixel of a job section's fit grid, worked out from how ``render_section`` drew
it, so a fit can be scored against the truth with no engine in the oracle."""

from __future__ import annotations

import cv2
import numpy as np

from tests.deformable_synthetic import (
    ATLAS_TO_SECTION,
    SECTION_MM_PER_PX,
    SMOOTH_FIELD,
    SyntheticAtlas,
)
from tests.synthetic_job import SECTION_SHRINK


def true_native_map(fit_size: tuple[int, int]) -> np.ndarray:
    """``(H, W, 2)``: the native atlas pixel ``[x, y]`` each fit-grid pixel of a
    synthetic job section shows, under ``SMOOTH_FIELD``."""
    width, height = fit_size
    drawn_x = (np.arange(width) + 0.5) / SECTION_SHRINK - 0.5
    drawn_y = (np.arange(height) + 0.5) / SECTION_SHRINK - 0.5
    grid_x, grid_y = (a.astype(np.float32) for a in np.meshgrid(drawn_x, drawn_y))
    pushed = cv2.remap(SMOOTH_FIELD().astype(np.float32), grid_x, grid_y, cv2.INTER_LINEAR)
    placed_x = grid_x + pushed[..., 0] / SECTION_MM_PER_PX
    placed_y = grid_y + pushed[..., 1] / SECTION_MM_PER_PX
    inverse = np.linalg.inv(ATLAS_TO_SECTION)
    return np.stack(
        [
            inverse[0, 0] * placed_x + inverse[0, 1] * placed_y + inverse[0, 2],
            inverse[1, 0] * placed_x + inverse[1, 1] * placed_y + inverse[1, 2],
        ],
        axis=-1,
    )


def tissue_pixels(truth: np.ndarray, plane: int) -> np.ndarray:
    """The fit-grid pixels well inside the tissue of atlas plane *plane*."""
    labels = SyntheticAtlas().annotation[plane].astype(np.float32)
    seen = cv2.remap(
        labels,
        truth[..., 0].astype(np.float32),
        truth[..., 1].astype(np.float32),
        cv2.INTER_NEAREST,
    )
    return cv2.erode((seen > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def mean_error_px(native_map: np.ndarray, truth: np.ndarray, inside: np.ndarray) -> float:
    """The mean distance in native atlas pixels from *native_map* to *truth*
    over the *inside* pixels."""
    return float(np.linalg.norm(native_map - truth, axis=-1)[inside].mean())
