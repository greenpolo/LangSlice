"""emlddmm's affine step follows the atlas's size, and a plane fit that stayed put says so."""

from __future__ import annotations

import pytest

from langslice.engines._emlddmm.run import still_warning
from langslice.engines._emlddmm.settings import EXAMPLE, atlas_spread, atlas_step_scale

WAXHOLM_RAT_39UM = (1024 * 39.0, 512 * 39.0, 512 * 39.0)
ALLEN_MOUSE_25UM = (528 * 25.0, 320 * 25.0, 456 * 25.0)


def test_published_atlas_keeps_the_published_step() -> None:
    """The mouse atlas the step was tuned on keeps it unchanged."""
    assert atlas_step_scale(ALLEN_MOUSE_25UM) == pytest.approx(1.0)


def test_rat_atlas_step_grows_with_its_spread() -> None:
    """The Waxholm rat box has about 87 times the mouse box's spread."""
    assert atlas_step_scale(WAXHOLM_RAT_39UM) == pytest.approx(86.6, rel=0.01)


def test_spread_is_the_box_second_moment() -> None:
    """A unit-free check: doubling every extent multiplies the spread by 2**5."""
    x, y, z = ALLEN_MOUSE_25UM
    doubled = (2 * x, 2 * y, 2 * z)
    assert atlas_spread(doubled) == pytest.approx(32 * atlas_spread(ALLEN_MOUSE_25UM))


def test_still_warning_only_when_both_angles_stayed() -> None:
    """A fit that moved either angle by the threshold says nothing; one that moved neither warns."""
    still = EXAMPLE.still_deg
    assert still_warning(0.0, 0.0).startswith("STILL")
    assert still_warning(still / 2, -still / 2).startswith("STILL")
    assert still_warning(still, 0.0) == ""
    assert still_warning(0.0, -3.0) == ""
