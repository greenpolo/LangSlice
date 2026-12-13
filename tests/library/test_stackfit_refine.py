"""``langslice.engines.stackfit.refine_stack``: the stack's angles, size,
depths and in-plane maps refined together from one placement."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from langslice.core.refusal import RefusalCode, Refused
from langslice.engines import stackfit
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

QUICK = replace(stackfit.REFINE, iterations=60, probe_iterations=20)


def test_a_refinement_brings_shifted_sections_back_and_writes() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        truth = np.array([s.position_mm for s in sections])
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        shifted = truth + 0.03
        found = stackfit.refine_stack(
            sections,
            images,
            sampler,
            positions_mm=shifted,
            spacing_mm=0.05,
            refine=replace(QUICK, iterations=120),
        )
        assert found.positions_mm.shape == (1, 3) and found.linear.shape == (1, 3, 2, 3)
        assert float(np.abs(found.positions_mm[0] - truth).mean()) < 0.03
        assert found.totals[0] <= found.start_totals[0]
        written = job.write(found.proposals(), angles=found.angles)
        assert written.ok
        placed = sorted(job.sections, key=lambda s: s.position_mm)
        assert np.allclose([s.position_mm for s in placed], found.positions_mm[0], atol=1e-3)


def test_seeds_run_side_by_side_and_the_least_total_is_kept() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        seeds = ((0.0, 0.0), (-3.0, 0.0), (0.0, 3.0))
        found = stackfit.refine_stack(sections, images, sampler, seeds_deg=seeds, refine=QUICK)
        assert found.seeds_deg.shape == (3, 2) and found.angles_deg.shape == (3, 2)
        assert found.best == int(np.argmin(found.totals))
        assert np.all(found.totals <= found.start_totals + 1e-6)
        assert len(found.proposals(seed=2)) == 2 * len(sections)
        assert found.angle_rise.shape == (2, 2) and np.isfinite(found.angle_rise).all()


def test_what_is_held_does_not_move() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        start = np.array([s.position_mm for s in sections])
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        found = stackfit.refine_stack(
            sections,
            images,
            sampler,
            angles=(2.0, -1.0),
            seeds_deg=((0.0, 0.0), (0.0, 4.0)),
            hold={"pitch", "depths"},
            refine=QUICK,
        )
        assert np.allclose(found.angles_deg[:, 0], 2.0)
        assert np.allclose(found.positions_mm, start[None], atol=1e-6)
        assert not np.allclose(found.angles_deg[:, 1], [-1.0, 3.0])
        assert np.isnan(found.angle_rise[0]).all() and np.isfinite(found.angle_rise[1]).all()
        fixed = stackfit.refine_stack(
            sections,
            images,
            sampler,
            hold=stackfit.HOLDABLE,
            refine=QUICK,
        )
        assert np.allclose(
            fixed.linear[0], np.stack([s.fit_to_native for s in sections]), atol=1e-3
        )


def test_a_refinement_starts_from_a_depth_search() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        search = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=[0.05, 0.1, 0.15, 0.2, 0.25],
            settings=replace(stackfit.SEARCH, iterations=30),
            search=stackfit.DepthSearchSettings(scales=(1.0,), extend=0),
        )
        found = stackfit.refine_stack(sections, images, sampler, start=search, refine=QUICK)
        assert np.allclose(
            found.positions_mm[0], search.positions_mm, atol=QUICK.iterations * QUICK.rate_depth_mm
        )
        again = stackfit.refine_stack(sections, images, sampler, start=found, refine=QUICK)
        assert again.totals[0] <= found.totals[0] + 1e-3


def test_bad_inputs_are_refused() -> None:
    def broadcast(sample: stackfit.AtlasSample, images: stackfit.PairImages) -> torch.Tensor:
        return stackfit.losses.outline(sample.inside, images.tissue, images.background)

    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        with pytest.raises(Refused) as held:
            stackfit.refine_stack(sections, images, sampler, hold={"roll"})
        assert held.value.code is RefusalCode.BAD_ARGUMENT
        with pytest.raises(Refused) as reordered:
            stackfit.refine_stack(sections[::-1], images, sampler)
        assert reordered.value.code is RefusalCode.BAD_ARGUMENT
        with pytest.raises(Refused) as shaped:
            stackfit.refine_stack(sections, images, sampler, loss=broadcast, refine=QUICK)
        assert shaped.value.code is RefusalCode.BAD_ARGUMENT
        bare = replace(images, tissue=torch.zeros_like(images.tissue), masked=True)
        with pytest.raises(Refused) as empty:
            stackfit.refine_stack(sections, bare, sampler, refine=QUICK)
        assert empty.value.code is RefusalCode.PRECONDITION
        assert sections[0].id in str(empty.value)


def test_the_cutting_order_holds_and_spacing_alone_can_move() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        found = stackfit.refine_stack(
            sections, images, sampler, positions_mm=[0.1, 0.1, 0.2], spacing_mm=0.05, refine=QUICK
        )
        steps = np.diff(found.positions_mm[0])
        assert (steps >= QUICK.least_step_share * 0.05 - 1e-6).all()
        spaced = stackfit.refine_stack(
            sections,
            images,
            sampler,
            hold=stackfit.HOLDABLE - {"spacing"},
            refine=QUICK,
        )
        assert np.isfinite(spaced.spacing_mm).all()
