"""The preprocessing steps: resampling to a pixel size reads a warped start exactly, the edge
channel carries its own weight, and neither makes a mask."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.registration import RegistrationInputs, channels
from langslice.core.geometry.transforms import AffineTransform, DisplacementField
from langslice.engines.stain import EdgeChannel, ResampleToSpacing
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


def test_no_step_makes_a_mask() -> None:
    raw = _raw()
    placed = ResampleToSpacing(40.0)(raw)
    assert placed.fixed_mask is None and placed.moving_mask is None
    made = EdgeChannel()(placed)
    assert made.fixed_mask is None and made.moving_mask is None


def test_the_edge_channel_carries_its_weight_and_the_first_channels_metric() -> None:
    edged = EdgeChannel(weight=0.5)(ResampleToSpacing(40.0)(_raw()))
    assert channels(edged.fixed).shape[-1] == 2 and channels(edged.moving).shape[-1] == 2
    assert edged.weights == (1.0, 0.5) and edged.metric == (None, None)


def test_the_edge_channel_says_to_regrid_first() -> None:
    with pytest.raises(ValueError, match="ResampleToSpacing"):
        EdgeChannel()(_raw())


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
