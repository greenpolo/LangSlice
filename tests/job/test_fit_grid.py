"""A fit of one's own: the section and atlas on one grid, and the fit back as a proposal."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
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


def test_every_array_of_a_grid_is_one_grid_and_a_square_grid_stacks() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        full = section.grid()
        width, height = section.fit_size
        assert full.shape == (height, width)
        assert full.images["preprocessed"].shape == full.shape
        assert full.atlas["nissl"].shape == full.shape
        assert full.labels.dtype == np.int64 and full.labels.shape == full.shape
        assert full.spacing_mm == pytest.approx(section.mm_per_px)
        small = section.grid(size=64)
        assert max(small.shape) == 64
        squares = [job.section(name).grid(size=48, square=True) for name in POSITIONS]
        batch = np.stack([one.atlas["nissl"] for one in squares])
        assert batch.shape == (3, 48, 48)
        assert np.count_nonzero(small.labels) > 0.2 * small.labels.size


def test_the_identity_fit_is_the_placement_the_section_has() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        grid = section.grid(size=96)
        proposal = grid.proposal(affine=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert proposal.deformation is None
        assert proposal.matrix is not None
        held = section.fit_to_native
        assert np.allclose(np.asarray(proposal.matrix)[:2], np.asarray(held)[:2], atol=1e-6)


def test_a_written_shift_moves_the_atlas_by_that_shift_on_the_grid() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        before = section.grid(size=128)
        brain = before.labels > 0
        expected = _shifted(before.atlas["nissl"], SHIFT_PX)
        affine = [[1.0, 0.0, SHIFT_PX], [0.0, 1.0, 0.0]]
        written = job.write([before.proposal(affine=affine)])
        assert written.ok, written
        after = job.section(SECTION).grid(size=128)
        moved = after.atlas["nissl"]
        assert _interior_error(moved, expected, brain) < 0.1 * _interior_error(
            before.atlas["nissl"], expected, brain
        )


def test_a_written_displacement_is_the_deformation_and_reads_back_on_the_grid() -> None:
    with slab_job(positions=POSITIONS) as job:
        identity = job.section(SECTION).grid(size=32).proposal(affine=np.eye(3))
        assert job.write([identity]).ok
        section = job.section(SECTION)
        before = section.grid(size=128)
        brain = before.labels > 0
        flow = np.zeros((*before.shape, 2))
        flow[..., 0] = SHIFT_PX
        proposal = before.proposal(displacement=flow, method="shift", settings={"px": SHIFT_PX})
        assert proposal.deformation is not None
        written = job.write([proposal])
        assert written.ok, written
        after = job.section(SECTION).grid(size=128, start="current")
        expected = _shifted(before.atlas["nissl"], SHIFT_PX)
        assert _interior_error(after.atlas["nissl"], expected, brain) < 0.1 * _interior_error(
            before.atlas["nissl"], expected, brain
        )


def test_unfold_smooths_a_folding_displacement_until_it_folds_no_more() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert job.write([job.section(SECTION).grid(size=32).proposal(affine=np.eye(3))]).ok
        grid = job.section(SECTION).grid(size=64)
        flow = np.zeros((*grid.shape, 2))
        flow[:, 30:34, 0] = -6.0
        folded = grid.proposal(displacement=flow)
        unfolded = grid.proposal(displacement=flow, unfold=True)
        assert folded.stored.warp.record.diagnostics["fold_fraction"] > 0
        assert unfolded.stored.warp.record.diagnostics["fold_fraction"] == 0


def test_masks_of_either_kind_land_on_the_grid() -> None:
    from langslice.job.masks import AtlasMask, SectionMask

    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        grid = section.grid(size=96)
        regions = job.atlas.regions(sorted({int(v) for v in np.unique(grid.labels) if v})[:1])
        on_grid = grid.mask(AtlasMask.from_regions(regions))
        assert on_grid.shape == grid.shape and on_grid.dtype == bool
        assert np.array_equal(on_grid, np.isin(grid.labels, regions.ids))
        tissue = grid.mask(SectionMask.full(section))
        assert tissue.shape == grid.shape and tissue.mean() > 0.9
        with pytest.raises(RefusedError) as refused:
            grid.mask(np.ones(grid.shape, bool))
        assert refused.value.code == RefusalCode.BAD_ARGUMENT


def test_a_fit_of_the_wrong_shape_is_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        grid = job.section(SECTION).grid(size=32)
        for bad in ({}, {"displacement": np.zeros((5, 5, 2))}, {"affine": np.eye(4)}):
            with pytest.raises(RefusedError) as refused:
                grid.proposal(**bad)
            assert refused.value.code == RefusalCode.BAD_ARGUMENT
