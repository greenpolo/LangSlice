"""The preprocessing steps: each runs alone and in another order, none makes
a mask unless named, and ``StainPreparation`` is its steps in order."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import RegistrationInputs, channels
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import (
    EdgeChannel,
    FootprintMasks,
    MaskMovingImage,
    Regrid,
    RescaleMovingIntensity,
    StainPreparation,
    WindowFixedIntensity,
)
from tests.deformable_synthetic import (
    ATLAS_TO_SECTION,
    SECTION_MM_PER_PX,
    SMOOTH_FIELD,
    SyntheticAtlas,
    placement,
    render_section,
)


def _raw(moving_mask: bool = False) -> RegistrationInputs:
    """The synthetic section (0..255) and atlas plane as they are."""
    atlas = SyntheticAtlas()
    drawn, _ = render_section(atlas, SMOOTH_FIELD(), seed=0)
    planes = placement().on(atlas)
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    on_um = homogeneous(to_um[:, :2], to_um[:, 2])
    gray = np.asarray(drawn.convert("L"), dtype=np.float32)
    step = SECTION_MM_PER_PX
    initial = (
        AffineTransform(on_um)
        @ AffineTransform(np.linalg.inv(ATLAS_TO_SECTION))
        @ AffineTransform(np.diag([1.0 / step, 1.0 / step, 1.0]))
    )
    labels = np.asarray(planes.sample("annotation"))
    compared = None
    if moving_mask:
        compared = np.ones(labels.shape, dtype=bool)
        compared[: labels.shape[0] // 3] = False
    return RegistrationInputs(
        fixed=Image.from_spacing(gray, (step, step)),
        moving=Image(np.asarray(planes.sample("template"), dtype=np.float32), on_um),
        initial_transform=initial,
        labels=Image(labels, on_um),
        moving_mask=compared,
    )


def _same(first: RegistrationInputs, second: RegistrationInputs) -> None:
    assert np.array_equal(first.fixed.array, second.fixed.array)
    assert np.array_equal(first.moving.array, second.moving.array)
    assert np.array_equal(first.moving.affine, second.moving.affine)
    assert np.array_equal(np.asarray(first.fixed_mask), np.asarray(second.fixed_mask))
    assert np.array_equal(np.asarray(first.moving_mask), np.asarray(second.moving_mask))
    assert first.weights == second.weights and first.metric == second.metric


@pytest.mark.parametrize("moving_mask", [False, True])
def test_stain_preparation_is_its_steps_in_order(moving_mask: bool) -> None:
    preparation = StainPreparation(spacing_um=40.0)
    through = _raw(moving_mask)
    for step in preparation.steps:
        through = step(through)
    _same(preparation(_raw(moving_mask)), through)
    assert [type(step).__name__ for step in preparation.steps] == [
        "RescaleMovingIntensity",
        "MaskMovingImage",
        "Regrid",
        "FootprintMasks",
        "WindowFixedIntensity",
        "EdgeChannel",
    ]


def test_no_step_makes_a_mask_but_footprint_masks() -> None:
    raw = _raw()
    for step in (RescaleMovingIntensity(), MaskMovingImage(), Regrid(40.0)):
        made = step(raw)
        assert made.fixed_mask is None and made.moving_mask is None
    placed = Regrid(40.0)(raw)
    for step in (WindowFixedIntensity(), EdgeChannel()):
        made = step(placed)
        assert made.fixed_mask is None and made.moving_mask is None
    masked = FootprintMasks()(placed)
    assert masked.fixed_mask is not None and masked.moving_mask is not None


def test_each_step_runs_alone_and_in_another_order() -> None:
    raw = _raw()
    windowed = WindowFixedIntensity()(raw)
    assert float(np.min(windowed.fixed.array)) == 0.0
    assert float(np.max(windowed.fixed.array)) == 1.0
    rescaled = RescaleMovingIntensity()(raw)
    assert float(np.max(rescaled.moving.array)) == pytest.approx(1.0)
    edged = EdgeChannel(weight=0.5)(Regrid(40.0)(raw))
    assert channels(edged.fixed).shape[-1] == 2 and edged.weights == (1.0, 0.5)
    other = WindowFixedIntensity()(FootprintMasks()(EdgeChannel()(Regrid(40.0)(raw))))
    assert channels(other.moving).shape[-1] == 2
    assert other.fixed_mask is not None


def test_a_step_that_reads_one_grid_says_to_regrid_first() -> None:
    for step in (FootprintMasks(), EdgeChannel()):
        with pytest.raises(ValueError, match="Regrid"):
            step(_raw())
