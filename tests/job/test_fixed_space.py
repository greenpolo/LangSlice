"""A registration of one's own: a section's fixed image space with the atlas resampled into it,
and the registration back as a registration."""

from __future__ import annotations

import re

import numpy as np
import pytest

from langslice.core.refusal import RefusedError
from tests.slab_job import POSITIONS, slab_job

SECTION = "s1.png"
SHIFT_PX = 3.0
BAND = slice(20, -20)


def _interior_error(moved: np.ndarray, expected: np.ndarray, region: np.ndarray) -> float:
    held = region[BAND, BAND]
    return float(np.abs(moved[BAND, BAND] - expected[BAND, BAND])[held].mean())


def _shifted(values: np.ndarray, dx: float) -> np.ndarray:
    import cv2

    height, width = values.shape
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(values, xs + np.float32(dx), ys, cv2.INTER_LINEAR)


def test_every_array_of_a_fixed_space_is_on_one_grid_and_square_spaces_stack() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        full = section.fixed_space()
        width, height = section.fixed_size
        assert full.shape == (height, width)
        assert full.fixed["preprocessed"].shape == full.shape
        assert full.moving["nissl"].shape == full.shape
        assert full.labels.dtype == np.int64 and full.labels.shape == full.shape
        assert full.spacing_mm == pytest.approx(section.spacing_mm)
        small = section.fixed_space(size=64)
        assert max(small.shape) == 64
        squares = [job.section(name).fixed_space(size=48, square=True) for name in POSITIONS]
        batch = np.stack([one.moving["nissl"] for one in squares])
        assert batch.shape == (3, 48, 48)
        assert np.count_nonzero(small.labels) > 0.2 * small.labels.size


def test_the_identity_fit_is_the_placement_the_section_has() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        space = section.fixed_space(size=96)
        registration = space.registration(affine=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert registration.deformation is None
        assert registration.matrix is not None
        held = section.fixed_to_moving
        assert np.allclose(np.asarray(registration.matrix)[:2], np.asarray(held)[:2], atol=1e-6)


def test_a_written_affine_shift_moves_the_resampled_atlas_by_that_shift() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        before = section.fixed_space(size=128)
        brain = before.labels > 0
        expected = _shifted(before.moving["nissl"], SHIFT_PX)
        affine = [[1.0, 0.0, SHIFT_PX], [0.0, 1.0, 0.0]]
        written = job.write([before.registration(affine=affine)])
        assert written.ok, written
        after = job.section(SECTION).fixed_space(size=128)
        moved = after.moving["nissl"]
        assert _interior_error(moved, expected, brain) < 0.1 * _interior_error(
            before.moving["nissl"], expected, brain
        )


def test_a_written_displacement_field_is_the_deformation_and_resamples_back() -> None:
    with slab_job(positions=POSITIONS) as job:
        identity = job.section(SECTION).fixed_space(size=32).registration(affine=np.eye(3))
        assert job.write([identity]).ok
        section = job.section(SECTION)
        before = section.fixed_space(size=128)
        brain = before.labels > 0
        field = np.zeros((*before.shape, 2))
        field[..., 0] = SHIFT_PX
        registration = before.registration(
            displacement_field=field, method="shift", settings={"px": SHIFT_PX}
        )
        assert registration.deformation is not None
        written = job.write([registration])
        assert written.ok, written
        after = job.section(SECTION).fixed_space(size=128, initial_transform="current")
        expected = _shifted(before.moving["nissl"], SHIFT_PX)
        assert _interior_error(after.moving["nissl"], expected, brain) < 0.1 * _interior_error(
            before.moving["nissl"], expected, brain
        )


def test_unfold_smooths_a_folding_displacement_field_until_it_folds_no_more() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert job.write(
            [job.section(SECTION).fixed_space(size=32).registration(affine=np.eye(3))]
        ).ok
        space = job.section(SECTION).fixed_space(size=64)
        field = np.zeros((*space.shape, 2))
        field[:, 30:34, 0] = -6.0
        folded = space.registration(displacement_field=field)
        unfolded = space.registration(displacement_field=field, unfold=True)
        assert folded.warp.record.diagnostics["fold_fraction"] > 0
        assert unfolded.warp.record.diagnostics["fold_fraction"] == 0


def test_masks_of_either_kind_resample_into_the_space() -> None:
    from langslice.job.masks import AtlasMask, SectionMask

    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        space = section.fixed_space(size=96)
        regions = job.atlas.regions(sorted({int(v) for v in np.unique(space.labels) if v})[:1])
        resampled_mask = space.mask(AtlasMask.from_regions(regions))
        assert resampled_mask.shape == space.shape and resampled_mask.dtype == bool
        assert np.array_equal(resampled_mask, np.isin(space.labels, regions.ids))
        tissue = space.mask(SectionMask.full(section))
        assert tissue.shape == space.shape and tissue.mean() > 0.9
        width, height = section.fixed_size
        assert np.array_equal(space.mask(np.ones((height, width), bool)), tissue)
        with pytest.raises(RefusedError, match="a fixed image grid mask is"):
            space.mask(np.ones((3, 3), bool))


def test_a_registration_of_the_wrong_shape_is_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        space = job.section(SECTION).fixed_space(size=32)
        for bad, words in (
            ({}, "give affine, displacement_field or both"),
            ({"displacement_field": np.zeros((5, 5, 2))}, "got (5, 5, 2)"),
            ({"affine": np.eye(4)}, "affine"),
        ):
            with pytest.raises(RefusedError, match=re.escape(words)):
                space.registration(**bad)


def test_a_box_space_covers_its_box_and_its_pixels_reach_every_coordinate_space() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        whole = section.fixed_space()
        box = (40, 30, 140, 110)
        part = section.fixed_space(box=box)
        assert part.shape == (80, 100)
        assert np.array_equal(
            part.fixed["preprocessed"], whole.fixed["preprocessed"][30:110, 40:140]
        )
        assert np.array_equal(part.labels, whole.labels[30:110, 40:140])
        corner = section.transform_points(np.array([[0.0, 0.0]]), src=part.reference, dst="fixed")
        assert np.allclose(corner, [[40.0, 30.0]])
        small = section.fixed_space(box=box, size=50)
        assert small.shape == (40, 50)
        back = section.transform_points(
            section.transform_points(np.array([[10.0, 20.0]]), src=small.reference, dst="native"),
            src="native",
            dst=small.reference,
        )
        assert np.allclose(back, [[10.0, 20.0]], atol=1e-6)
        for bad, words in (((0, 0, 1, 1), "at least 2 pixels"), ((0, 0, 5), "(x0, y0, x1, y1)")):
            with pytest.raises(RefusedError, match=re.escape(words)):
                section.fixed_space(box=bad)


def test_unfold_leaves_the_field_far_from_a_fold_as_it_was() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert job.write(
            [job.section(SECTION).fixed_space(size=32).registration(affine=np.eye(3))]
        ).ok
        space = job.section(SECTION).fixed_space(size=96)
        field = np.zeros((*space.shape, 2))
        field[:, 10:14, 0] = -6.0
        ys, xs = np.mgrid[0 : space.shape[0], 0 : space.shape[1]]
        bump = 2.0 * np.exp(-((xs - 75.0) ** 2 + (ys - 40.0) ** 2) / (2 * 6.0**2))
        field[..., 1] += bump
        folded = space.registration(displacement_field=field)
        unfolded = space.registration(displacement_field=field, unfold=True)
        assert unfolded.warp.record.diagnostics["fold_fraction"] == 0
        before = np.asarray(folded.warp.record.field_mm)
        after = np.asarray(unfolded.warp.record.field_mm)
        rows, cols = before.shape[:2]
        far = (slice(int(rows * 0.3), int(rows * 0.55)), slice(int(cols * 0.68), int(cols * 0.88)))
        assert np.abs(before[far]).max() > 0.02
        assert np.allclose(after[far], before[far], atol=0.002)


def test_deformation_from_unfolds_a_map_of_ones_own_only_around_its_folds() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert job.write(
            [job.section(SECTION).fixed_space(size=32).registration(affine=np.eye(3))]
        ).ok
        section = job.section(SECTION)
        width, height = section.fixed_size
        xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height))
        grid = np.stack([xs, ys, np.ones_like(xs)], axis=-1)
        native = grid @ np.asarray(section.fixed_to_moving).T
        native[:, 20:24, 0] -= 6.0
        bump = 2.0 * np.exp(-((xs - 0.8 * width) ** 2 + (ys - 0.5 * height) ** 2) / (2 * 8.0**2))
        native[..., 1] += bump
        folded = section.deformation_from(native)
        unfolded = section.deformation_from(native, unfold=True)
        assert folded.warp.record.diagnostics["fold_fraction"] > 0
        assert unfolded.warp.record.diagnostics["fold_fraction"] == 0
        before = np.asarray(folded.warp.record.field_mm)
        after = np.asarray(unfolded.warp.record.field_mm)
        far = (
            slice(int(height * 0.4), int(height * 0.6)),
            slice(int(width * 0.7), int(width * 0.9)),
        )
        assert np.abs(before[far]).max() > 0.02
        assert np.allclose(after[far], before[far], atol=0.002)
