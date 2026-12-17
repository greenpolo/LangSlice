"""emlddmm's affine step follows the atlas's size."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from langslice.engines.emlddmm_fit.api import MIXTURE_NAMES, stack_method
from langslice.engines.emlddmm_fit.settings import atlas_spread, atlas_step_scale

WAXHOLM_RAT_39UM = (1024 * 39.0, 512 * 39.0, 512 * 39.0)
ALLEN_MOUSE_25UM = (528 * 25.0, 320 * 25.0, 456 * 25.0)


def test_rat_atlas_step_grows_with_its_spread() -> None:
    """The Waxholm rat box has about 87 times the mouse box's spread."""
    assert atlas_step_scale(WAXHOLM_RAT_39UM) == pytest.approx(86.6, rel=0.01)


def test_the_spread_of_a_box_is_its_volume_times_its_squared_extents_over_twelve() -> None:
    assert atlas_spread((1000.0, 2000.0, 3000.0)) == pytest.approx(
        1000.0 * 2000.0 * 3000.0 * (1e6 + 4e6 + 9e6) / 12.0
    )


def method_on(extent_um: tuple[float, float, float], *, rigid: bool) -> Any:
    stack = SimpleNamespace(
        weight_um=20.0,
        spacing_um=20.0,
        white_slide=True,
        images=np.zeros((1, 2, 2, 2)),
        dy=np.array([0.0, 1.0, 0.0]),
    )
    return stack_method(
        cast("Any", stack),
        [10, 5, 2],
        kernel_um=500.0,
        warp_freedom=10000.0,
        rigid=rigid,
        warp=True,
        atlas_extent_um=extent_um,
        mixture=dict.fromkeys(MIXTURE_NAMES),
        free_plane=False,
        out_of_plane=False,
    )


def test_the_affine_step_of_the_method_follows_the_atlas_and_stays_off_without_a_rigid_fit() -> (
    None
):
    mouse = method_on(ALLEN_MOUSE_25UM, rigid=True)
    rat = method_on(WAXHOLM_RAT_39UM, rigid=True)
    assert mouse.affine_learning_rate == pytest.approx(1e7, rel=0.01)
    assert rat.affine_learning_rate == pytest.approx(86.6e7, rel=0.01)
    assert method_on(WAXHOLM_RAT_39UM, rigid=False).affine_learning_rate == 0.0
