"""F0003: an Elastix affine that came back rotated or scaled far from its start says so."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.engines.elastix import moved_warning


def _linear(degrees: float, scale: float) -> np.ndarray:
    angle = np.radians(degrees)
    return scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


@pytest.mark.parametrize("degrees", [-86.0, -70.0, 45.0])
def test_f0003_a_large_rotation_is_warned_with_its_size(degrees: float) -> None:
    said = moved_warning(_linear(degrees, 1.0))
    assert f"rotated {degrees:.0f} degrees" in said
    assert "overlay" in said


@pytest.mark.parametrize("scale", [1.55, 0.6])
def test_f0003_a_large_scale_is_warned_with_its_size(scale: float) -> None:
    said = moved_warning(_linear(0.0, scale))
    assert f"scaled {scale:.2f}x" in said


@pytest.mark.parametrize("degrees, scale", [(0.0, 1.0), (29.0, 1.0), (-10.0, 1.45), (5.0, 0.7)])
def test_f0003_a_small_move_is_not_warned(degrees: float, scale: float) -> None:
    assert moved_warning(_linear(degrees, scale)) == ""
