"""The preprocessing steps: each runs alone and in another order, none makes
a mask unless named, and ``StainPreprocessing`` is its steps in order."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import RegistrationInputs, channels
from langslice.core.geometry.transforms import AffineTransform, DisplacementField
from langslice.engines import (
    EdgeChannel,
    FootprintMasks,
    MaskMovingImage,
    ResampleToSpacing,
    RescaleMovingIntensity,
    StainPreprocessing,
    WindowFixedIntensity,
)
from tests.allen_slab import (
    PIXELS_TO_PLANE,
    SECTION_MM_PER_PX,
    SMOOTH_FIELD,
    AllenSlab,
    placement,
    render_section,
)


def _raw(moving_mask: bool = False) -> RegistrationInputs:
    """The slab section (0..255) and atlas plane as they are."""
    atlas = AllenSlab()
    drawn, _ = render_section(atlas, SMOOTH_FIELD(), seed=0)
    planes = placement().on(atlas)
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    on_um = homogeneous(to_um[:, :2], to_um[:, 2])
    gray = np.asarray(drawn.convert("L"), dtype=np.float32)
    step = SECTION_MM_PER_PX
    initial = (
        AffineTransform(on_um)
        @ AffineTransform(PIXELS_TO_PLANE)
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
    preparation = StainPreprocessing(spacing_um=40.0)
    through = _raw(moving_mask)
    for step in preparation.steps:
        through = step(through)
    _same(preparation(_raw(moving_mask)), through)
    assert [type(step).__name__ for step in preparation.steps] == [
        "RescaleMovingIntensity",
        "MaskMovingImage",
        "ResampleToSpacing",
        "FootprintMasks",
        "WindowFixedIntensity",
        "EdgeChannel",
    ]


def test_no_step_makes_a_mask_but_footprint_masks() -> None:
    raw = _raw()
    for step in (RescaleMovingIntensity(), MaskMovingImage(), ResampleToSpacing(40.0)):
        made = step(raw)
        assert made.fixed_mask is None and made.moving_mask is None
    placed = ResampleToSpacing(40.0)(raw)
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
    edged = EdgeChannel(weight=0.5)(ResampleToSpacing(40.0)(raw))
    assert channels(edged.fixed).shape[-1] == 2 and edged.weights == (1.0, 0.5)
    other = WindowFixedIntensity()(FootprintMasks()(EdgeChannel()(ResampleToSpacing(40.0)(raw))))
    assert channels(other.moving).shape[-1] == 2
    assert other.fixed_mask is not None


def test_a_step_that_reads_one_grid_says_to_regrid_first() -> None:
    for step in (FootprintMasks(), EdgeChannel()):
        with pytest.raises(ValueError, match="ResampleToSpacing"):
            step(_raw())


def test_footprint_margin_reports_tissue_it_leaves_out() -> None:
    placed = ResampleToSpacing(40.0)(_raw())
    labels = np.asarray(placed.labels.array)
    tissue = np.zeros(labels.shape[:2], dtype=bool)
    tissue[:, :] = True
    placed = replace(placed, fixed_mask=tissue)
    tight = FootprintMasks(margin_um=0.0)(placed)
    left_out = tight.report["fixed_mask_left_out"]
    outside = float((labels == 0).mean())
    assert outside > 0.1
    assert left_out["fraction"] == pytest.approx(outside, abs=0.01)
    assert left_out["margin_um"] == 0.0
    warning = " ".join(tight.report["warnings"])
    assert "margin_um" in warning and "0 um" in warning
    wide = FootprintMasks(margin_um=3000.0)(placed)
    assert wide.report["fixed_mask_left_out"]["fraction"] == 0.0
    assert "warnings" not in wide.report


def test_resampling_reads_a_warped_start_as_the_affine_it_equals() -> None:
    """A warped initial transform (here a shift field, so the whole equals an affine) is read
    exactly: the images, labels and masks match the affine start's, and the moving initial
    transform after the new initial transform is the warped start again."""
    raw = _raw(moving_mask=True)
    initial = raw.initial_transform
    assert initial is not None
    shift_mm = np.array([0.3, -0.2])
    fixed = raw.fixed
    field = Image(np.broadcast_to(shift_mm, (*fixed.shape, 2)).copy(), fixed.affine)
    warped = initial @ DisplacementField(field)
    linear = initial @ AffineTransform(homogeneous(np.eye(2), shift_mm))
    step = ResampleToSpacing(40.0)
    from_warp = step(replace(raw, initial_transform=warped))
    from_affine = step(replace(raw, initial_transform=linear))
    assert from_affine.moving_initial_transform is None
    assert from_warp.moving_initial_transform is not None
    assert from_warp.moving.array.shape == from_affine.moving.array.shape
    assert np.allclose(from_warp.moving.affine, from_affine.moving.affine)
    assert np.allclose(from_warp.moving.array, from_affine.moving.array, atol=1e-2)
    assert np.array_equal(np.asarray(from_warp.labels), np.asarray(from_affine.labels))
    assert np.array_equal(np.asarray(from_warp.moving_mask), np.asarray(from_affine.moving_mask))
    assert np.array_equal(from_warp.fixed.array, from_affine.fixed.array)
    held = from_warp.initial_transform
    assert held is not None
    points = from_warp.fixed.index_to_physical(from_warp.fixed.index_grid())
    whole = from_warp.moving_initial_transform @ held
    assert np.allclose(whole.transform_points(points), warped.transform_points(points))
