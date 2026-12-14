"""A FireANTs loss of its own still leaves out what the masks exclude."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from langslice.core.fits.deformable.settings import FitSettings
from langslice.engines._fireants.engine import _batched, import_fireants, run_engine
from langslice.engines._shared.stain import prepare_fit
from tests.deformable_synthetic import SMOOTH_FIELD, SyntheticAtlas, placement, render_section


def test_a_loss_of_fireants_own_sees_the_masked_pixels_as_zero() -> None:
    torch = import_fireants()
    image = np.full((6, 8), 0.5, dtype=np.float32)
    mask = np.zeros((6, 8), dtype=bool)
    mask[:, :4] = True
    inputs = SimpleNamespace(spacing_mm=(0.1, 0.1), origin_mm=(0.0, 0.0))
    ours = _batched(torch, inputs, [image], mask, "cpu")
    theirs = _batched(torch, inputs, [image], mask, "cpu", mask_channel=False)
    assert ours().shape[1] == 2
    seen = theirs()[0, 0].cpu().numpy()
    assert theirs().shape[1] == 1
    assert np.allclose(seen[:, :4], 0.5)
    assert np.allclose(seen[:, 4:], 0.0)


def _fit_with_noise_outside_the_masks(seed: int, options: dict[str, object]) -> np.ndarray:
    atlas = SyntheticAtlas()
    drawn, _ = render_section(atlas, SMOOTH_FIELD(), seed=0)
    prepared = prepare_fit(drawn, atlas, placement(), FitSettings(detail="coarse"))
    inputs = prepared.inputs
    rows, cols = inputs.fixed.shape
    left_out = np.zeros((rows, cols), dtype=bool)
    left_out[:, : cols // 4] = True
    fixed_mask = np.asarray(inputs.fixed_mask, dtype=bool) & ~left_out
    moving_mask = np.asarray(inputs.moving_mask, dtype=bool) & ~left_out
    noise = np.random.default_rng(seed).uniform(0.0, 1.0, (4, rows, cols)).astype(np.float32)

    def noisy(array: np.ndarray | None, mask: np.ndarray, layer: int) -> np.ndarray | None:
        if array is None:
            return None
        return np.where(mask, array, noise[layer]).astype(array.dtype)

    changed = replace(
        inputs,
        fixed=noisy(inputs.fixed, fixed_mask, 0),
        moving=noisy(inputs.moving, moving_mask, 1),
        fixed_edges=noisy(inputs.fixed_edges, fixed_mask, 2),
        moving_edges=noisy(inputs.moving_edges, moving_mask, 3),
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
    )
    return run_engine(changed, prepared.settings, options).field_mm


@pytest.mark.slow
def test_pixels_outside_the_masks_cannot_change_a_fit_with_a_loss_of_fireants_own() -> None:
    options = {"loss_type": "mse"}
    first = _fit_with_noise_outside_the_masks(1, options)
    second = _fit_with_noise_outside_the_masks(2, options)
    assert np.abs(first).max() > 0.0
    assert np.allclose(first, second, atol=1e-6)
