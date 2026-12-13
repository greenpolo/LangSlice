"""A FireANTs loss of its own still leaves out what the masks exclude."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from langslice.engines._fireants.engine import _batched, import_fireants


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
