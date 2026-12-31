"""Arithmetic done a band of rows at a time gives what the whole image at once gives."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry import bands
from langslice.core.stack.deformable_record import displacement_in, jacobian_determinant


@pytest.fixture
def many_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bands, "BANDS", type(bands.BANDS)(least_pixels=1))


@pytest.mark.usefixtures("many_bands")
@pytest.mark.parametrize("height", [2, 3, 7, 61])
def test_the_jacobian_has_no_seams_between_bands(height: int) -> None:
    rng = np.random.default_rng(height)
    field_mm = rng.normal(size=(height, 40, 2)).astype(np.float32)
    u, v = (field_mm[..., k].astype(np.float64) / 0.02 for k in range(2))
    (du_dy, du_dx), (dv_dy, dv_dx) = np.gradient(u), np.gradient(v)
    whole = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
    assert np.array_equal(jacobian_determinant(field_mm, 0.02), whole)


@pytest.mark.usefixtures("many_bands")
def test_bands_come_back_in_the_rows_order() -> None:
    rows = bands.joined(lambda rows: np.arange(rows.start, rows.stop), (103, 5))
    assert np.array_equal(rows, np.arange(103))
    field_mm = np.random.default_rng(0).normal(size=(103, 5, 2)).astype(np.float32)
    footprint = field_mm[..., 0] > 0
    whole = np.linalg.norm(field_mm, axis=-1)[footprint]
    assert np.array_equal(displacement_in(field_mm, footprint), whole)


@pytest.mark.usefixtures("many_bands")
def test_an_error_in_a_band_is_raised() -> None:
    def broken(rows: slice) -> np.ndarray:
        raise ValueError(f"row {rows.start}")

    with pytest.raises(ValueError, match="row 0"):
        bands.joined(broken, (64, 4))
