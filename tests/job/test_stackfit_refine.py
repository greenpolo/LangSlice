"""``langslice.engines.stackfit.refine_stack``: the stack's angles, size,
depths and in-plane maps refined together from one placement."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from langslice.core.atlas.sampler import AtlasSample
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import stackfit
from langslice.engines.stackfit.refine import HOLDABLE
from langslice.engines.stackfit.search import PairImages
from tests.slab_job import POSITIONS, fit_affine, slab_job

pytestmark = pytest.mark.slow

QUICK = replace(stackfit.REFINE, iterations=60, probe_iterations=20)
POSITIONS_MM = list(POSITIONS.values())
DEPTH_TOLERANCE_MM = 0.025
"""How near a refined depth must come to the plane a section was cut at: half
a voxel. The sections carry ``SMOOTH_FIELD``, and on the real anatomy of the
slab the best linear fit of a bent section lies 13 to 19 um behind its plane
(3 um with no field)."""


def test_a_refinement_brings_shifted_sections_back_and_writes() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        truth = np.array([s.position_mm for s in sections])
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        shifted = truth + 0.1
        found = stackfit.refine_stack(
            sections,
            images,
            sampler,
            positions_mm=shifted,
            spacing_mm=0.4,
            refine=replace(QUICK, iterations=120),
        )
        assert found.positions_mm.shape == (1, 3) and found.affine.shape == (1, 3, 2, 3)
        assert np.abs(found.positions_mm[0] - truth).max() < DEPTH_TOLERANCE_MM
        assert found.totals[0] <= found.start_totals[0]
        written = job.write(found.registrations(), angles=found.angles)
        assert written.ok
        placed = sorted(job.sections, key=lambda s: s.position_mm)
        assert np.allclose([s.position_mm for s in placed], found.positions_mm[0], atol=1e-3)


def test_seeds_run_side_by_side_and_the_least_total_is_kept() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        seeds = ((0.0, 0.0), (-3.0, 0.0), (0.0, 3.0))
        found = stackfit.refine_stack(sections, images, sampler, seeds_deg=seeds, refine=QUICK)
        assert found.seeds_deg.shape == (3, 2) and found.angles_deg.shape == (3, 2)
        assert found.best == int(np.argmin(found.totals))
        assert np.all(found.totals <= found.start_totals + 1e-6)
        assert np.abs(found.angles_deg).max() < 1.0
        assert np.abs(found.seeds_deg - np.array(seeds)).max() == 0.0
        assert len(found.registrations(seed=2)) == 2 * len(sections)
        assert found.angle_rise.shape == (2, 2) and np.isfinite(found.angle_rise).all()


def test_what_is_held_does_not_move() -> None:
    with slab_job(positions=POSITIONS) as job:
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
        assert np.abs(found.angles_deg[:, 1]).max() < 0.5
        assert np.isnan(found.angle_rise[0]).all() and np.isfinite(found.angle_rise[1]).all()
        fixed = stackfit.refine_stack(
            sections,
            images,
            sampler,
            hold=HOLDABLE,
            refine=QUICK,
        )
        assert np.allclose(
            fixed.affine[0], np.stack([s.fixed_to_moving for s in sections]), atol=1e-3
        )


def test_a_refinement_starts_from_a_depth_search() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        search = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
            settings=replace(stackfit.SEARCH, iterations=30),
            search=stackfit.DepthSearchSettings(scales=(1.0,), extend=0),
        )
        untouched = stackfit.refine_stack(
            sections, images, sampler, initial_transform=search, refine=replace(QUICK, iterations=0)
        )
        assert np.allclose(untouched.positions_mm[0], search.positions_mm, atol=1e-6)
        found = stackfit.refine_stack(
            sections, images, sampler, initial_transform=search, refine=QUICK
        )
        assert np.allclose(search.positions_mm, POSITIONS_MM, atol=1e-4)
        assert np.allclose(found.positions_mm[0], search.positions_mm, atol=DEPTH_TOLERANCE_MM)
        again = stackfit.refine_stack(
            sections, images, sampler, initial_transform=found, refine=QUICK
        )
        assert again.totals[0] <= found.totals[0] + 1e-3


def test_bad_inputs_are_refused() -> None:
    def broadcast(sample: AtlasSample, images: PairImages) -> torch.Tensor:
        return stackfit.losses.outline(sample.inside, images.tissue, images.background)

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        with pytest.raises(RefusedError) as held:
            stackfit.refine_stack(sections, images, sampler, hold={"roll"})
        assert held.value.code is RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as short:
            stackfit.refine_stack(sections, images, sampler, positions_mm=[0.1, 0.2])
        assert short.value.code is RefusalCode.BAD_ARGUMENT
        assert "takes 3 numbers" in str(short.value)
        with pytest.raises(ValueError, match="at least one seed"):
            stackfit.refine_stack(sections, images, sampler, seeds_deg=[])
        with pytest.raises(RefusedError) as reordered:
            stackfit.refine_stack(sections[::-1], images, sampler)
        assert reordered.value.code is RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as shaped:
            stackfit.refine_stack(sections, images, sampler, metric=broadcast, refine=QUICK)
        assert shaped.value.code is RefusalCode.BAD_ARGUMENT
        bare = replace(images, tissue=torch.zeros_like(images.tissue), masked=True)
        with pytest.raises(RefusedError) as empty:
            stackfit.refine_stack(sections, bare, sampler, refine=QUICK)
        assert empty.value.code is RefusalCode.PRECONDITION
        assert sections[0].id in str(empty.value)


def test_the_cutting_order_holds_and_spacing_alone_can_move() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        found = stackfit.refine_stack(
            sections, images, sampler, positions_mm=[0.1, 0.1, 0.2], spacing_mm=0.05, refine=QUICK
        )
        steps = np.diff(found.positions_mm[0])
        assert (steps >= QUICK.least_step_share * 0.05 - 1e-6).all()
        assert np.allclose(steps, 0.05, atol=0.003)
        spaced = stackfit.refine_stack(
            sections,
            images,
            sampler,
            positions_mm=[0.1, 0.13, 0.16],
            hold=HOLDABLE - {"spacing"},
            refine=QUICK,
        )
        assert np.allclose(spaced.positions_mm[0], [0.1, 0.13, 0.16])
        assert np.allclose(spaced.spacing_mm, 0.03, atol=1e-4)


def test_a_stack_cut_from_the_back_refines_with_falling_positions() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm, reverse=True)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        found = stackfit.refine_stack(sections, images, sampler, descending=True, refine=QUICK)
        assert np.allclose(found.positions_mm[0], POSITIONS_MM[::-1], atol=DEPTH_TOLERANCE_MM)
        assert (np.diff(found.positions_mm[0]) < 0).all()


def test_a_refinement_starts_from_given_maps_and_refuses_sections_with_none() -> None:
    with slab_job(positions=POSITIONS) as job:
        unplaced = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(unplaced, um_per_px=50.0)
        with pytest.raises(RefusedError) as bare:
            stackfit.refine_stack(unplaced, images, sampler, refine=QUICK)
        assert bare.value.code is RefusalCode.PRECONDITION
        assert "affine=" in str(bare.value) and unplaced[0].id in str(bare.value)
        search = stackfit.search_depths(
            unplaced,
            images,
            sampler,
            positions_mm=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
            settings=replace(stackfit.SEARCH, iterations=30),
            search=stackfit.DepthSearchSettings(scales=(1.0,), extend=0),
        )
        maps = search.kept.affine[np.arange(3), search.choice]
        still = replace(QUICK, iterations=0, probe_deg=0.0)
        kept = stackfit.refine_stack(
            unplaced, images, sampler, positions_mm=search.positions_mm, affine=maps, refine=still
        )
        from_search = stackfit.refine_stack(
            unplaced, images, sampler, initial_transform=search, refine=still
        )
        assert np.allclose(kept.affine[0], maps, atol=1e-3)
        assert np.allclose(kept.totals, from_search.totals, atol=1e-4)
        with pytest.raises(RefusedError) as shaped:
            stackfit.refine_stack(unplaced, images, sampler, affine=maps[:2], refine=QUICK)
        assert shaped.value.code is RefusalCode.BAD_ARGUMENT
        assert "takes 3 maps" in str(shaped.value)


def test_a_refinement_compares_the_atlas_image_the_settings_name() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        job.atlas.add_image("painted", regions={"root": 0.3, "CTX": 1.0})
        sampler = job.atlas.sampler(images=("painted",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        with pytest.raises(KeyError):
            stackfit.refine_stack(sections, images, sampler, refine=QUICK)
        painted = replace(stackfit.SEARCH, image="painted")
        found = stackfit.refine_stack(sections, images, sampler, settings=painted, refine=QUICK)
        assert np.isfinite(found.totals).all()
        assert found.totals[0] <= found.start_totals[0]
