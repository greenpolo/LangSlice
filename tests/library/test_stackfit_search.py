"""``langslice.engines.stackfit`` search pieces: class shares from the sampler,
the stain a class map explains, every section fitted at candidate planes at
once, and one candidate per section chosen in cutting order."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import torch

from langslice.engines import stackfit
from langslice.engines.stackfit.search import SEARCH
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job


def test_class_shares_are_the_regions_under_the_points() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        classes = job.atlas.regions(["STR", "TH"])
        sampler = job.atlas.sampler(device="cpu", classes=classes)
        plane = job.atlas.planes(0.15)
        y, x = np.mgrid[20:100:5, 20:140:5]
        xy = np.stack([x, y], axis=-1).astype(np.float64)
        labels = plane.sample("annotation", xy=xy)
        shares = sampler(torch.as_tensor(plane.points_um(xy), dtype=torch.float32)).classes
        assert shares is not None and shares.shape == (*labels.shape, 2)
        for k, name in enumerate(["STR", "TH"]):
            members = np.isin(labels, job.atlas.regions(name).ids)
            assert members.any()
            assert float(shares[..., k].numpy()[members].mean()) > 0.9
            assert float(shares[..., k].numpy()[~members].mean()) < 0.1


def test_a_stain_made_of_the_classes_is_explained_and_noise_is_not() -> None:
    generator = torch.Generator().manual_seed(3)
    classes = torch.zeros(2, 16, 16, 3)
    classes[:, :, :5, 0] = 1.0
    classes[:, :, 5:11, 1] = 1.0
    classes[:, :, 11:, 2] = 1.0
    brightness = torch.tensor([0.2, 0.9, 0.5])
    made = (classes * brightness).sum(dim=-1)[:, None]
    noise = torch.rand(2, 1, 16, 16, generator=generator)
    weight = torch.ones(2, 1, 16, 16)
    assert float(stackfit.losses.unexplained(made, classes, weight).max()) < 1e-3
    assert float(stackfit.losses.unexplained(noise, classes, weight).min()) > 0.8


def test_candidate_planes_find_the_plane_and_bring_a_moved_section_back() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        truth = np.stack([section.fit_to_native for section in sections])
        moved = sections[0].fit_to_native.copy()
        moved[:, 2] += [8.0, -6.0]
        assert job.write([sections[0].transform_from(moved)]).ok
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        fits = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=[0.15, 0.9],
            settings=replace(SEARCH, iterations=150),
        )
        assert fits.loss.shape == (3, 2)
        assert (fits.best() == 0).all()
        assert float(np.abs(fits.linear[0, 0, :, 2] - truth[0, :, 2]).max()) < 2.0
        written = job.write(fits.proposals(), angles=(0.0, 0.0))
        assert written.ok


def test_the_ordered_choice_keeps_the_order_and_the_spacing() -> None:
    positions = np.array([1.0, 2.0, 3.0, 4.0])
    cost = np.array(
        [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.9, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ]
    )
    free = stackfit.ordered_choice(cost, positions)
    assert free.tolist() == [0, 1, 2, 3]
    assert (np.diff(positions[free]) > 0).all()
    spaced = stackfit.ordered_choice(cost[:2], positions, spacing_mm=1.0, spacing_weight=10.0)
    assert spaced.tolist() == [0, 1]
    falling = cost[[1, 0]]
    assert stackfit.ordered_choice(falling, positions, descending=True).tolist() == [3, 0]


def test_region_extents_are_the_first_and_last_planes_that_cut_them() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        extents = job.atlas.extents(["STR", "CTX:left", "CTX:right"])
        striatum = extents[0]
        assert striatum.voxels > 0
        assert np.isclose(striatum.first_mm, 0.0, atol=1e-6)
        assert np.isclose(striatum.last_mm, 0.25, atol=1e-6)
        for extent in extents[1:]:
            assert extent.voxels > 0
            assert extent.first_mm <= extent.last_mm
        tilted = job.atlas.extents("STR", pitch_deg=10.0)[0]
        assert tilted.last_mm - tilted.first_mm > striatum.last_mm - striatum.first_mm


def test_tissue_pieces_coverage_and_a_deformation_per_piece() -> None:
    from langslice.plugin_api import SectionMask

    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section("s1.png")
        pieces = SectionMask.pieces(section, min_area_mm2=0.05)
        assert pieces and all(p.section_id == section.id for p in pieces)
        whole = SectionMask.tissue(section)
        assert np.all(pieces[0].weights <= whole.weights + 1e-6)
        found = section.coverage(job.atlas.regions(["CTX", "STR"]), tissue=whole)
        assert [c.name for c in found] == ["CTX", "STR"]
        for coverage in found:
            assert coverage.area_mm2 > 0 and 0.5 < coverage.covered <= 1.0
        moved = section.fit_to_native.copy()
        moved[:, 2] += [2.0, 0.0]
        proposal = section.pieces_deformation([(pieces[0], moved)])
        assert proposal.deformation is not None
        assert job.write([proposal]).ok


def test_search_depths_keeps_one_stack_size_and_orders_the_sections() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0, device=sampler.device)
        found = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=[0.0, 0.1, 0.2, 0.25],
            settings=replace(SEARCH, iterations=40),
            search=stackfit.DepthSearchSettings(scales=(0.9, 1.0, 1.1)),
        )
        assert found.scale in found.scales
        assert len(found.scales) == len(found.totals) == len(found.fits)
        assert np.all(np.diff(found.positions_mm) > 0)
        assert len(found.proposals()) == 2 * len(sections)
        steps = stackfit.ordered_choice(
            np.zeros((3, 4)), [0.0, 1.0, 2.0, 3.0], spacing_mm=[1.0, 2.0]
        )
        assert steps.tolist() == [0, 1, 3]


def test_initial_transform_puts_the_tissue_on_its_regions() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.sections[0]
        whole = section.initial_transform()
        sized = section.initial_transform(size=1.1, turn=False)
        on_cortex = section.initial_transform(["CTX"])
        for proposal in (whole, sized, on_cortex):
            assert proposal.matrix is not None
            assert np.all(np.isfinite(proposal.matrix))
        physical = section.fit_um_per_px / float(np.sqrt(np.prod(section.plane.px_um)))
        assert np.isclose(np.sqrt(abs(np.linalg.det(sized.matrix[:2, :2]))), 1.1 * physical)
        assert job.write([whole]).ok


def test_search_angles_searches_depths_once_and_fits_the_other_angles_near_that_path() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        search = stackfit.DepthSearchSettings(scales=(0.9, 1.1), angle_window_mm=0.1)
        options = {
            "positions_mm": [0.0, 0.1, 0.2, 0.25],
            "settings": replace(SEARCH, iterations=20),
            "search": search,
        }
        angles = [(-4.0, 3.0), (0.0, 0.0), (4.0, -3.0)]
        swept = stackfit.search_angles(sections, images, sampler, angles=angles, **options)
        assert swept.angles == angles and len(swept.searches) == 3 and swept.reference == 1
        assert swept.totals[swept.best] == min(swept.totals)
        alone = stackfit.search_depths(sections, images, sampler, **options)
        path = alone.positions_mm
        for (pitch, yaw), found in zip(angles, swept.searches, strict=True):
            assert round(alone.scale, 4) in found.scales
            fits = found.kept
            far = np.abs(fits.positions_mm - path[:, None]) > search.angle_window_mm + 1e-9
            assert np.isinf(fits.loss[far]).all() and np.isfinite(fits.loss[~far]).all()
            assert np.allclose(fits.pitch_deg, pitch) and np.allclose(fits.yaw_deg, yaw)


def test_a_loss_that_does_not_give_one_value_per_pair_is_refused() -> None:
    import pytest

    from langslice.core.refusal import RefusalCode, Refused

    def broadcast(sample: stackfit.AtlasSample, images: stackfit.PairImages) -> torch.Tensor:
        return stackfit.losses.outline(sample.inside, images.tissue, images.background)

    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        with pytest.raises(Refused) as refused:
            stackfit.fit_at_planes(
                sections, images, sampler, positions_mm=[0.1, 0.2], loss=broadcast
            )
        assert refused.value.code is RefusalCode.BAD_ARGUMENT
        assert "[:, None]" in refused.value.message


def _masked_ncc(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    axes = (-1, -2, -3)
    total = weight.sum(dim=axes, keepdim=True).clamp_min(1.0)
    da = a - (a * weight).sum(dim=axes, keepdim=True) / total
    db = b - (b * weight).sum(dim=axes, keepdim=True) / total
    cross = (weight * da * db).sum(dim=axes)
    spread = (weight * da.square()).sum(dim=axes) * (weight * db.square()).sum(dim=axes)
    return cross / spread.clamp_min(1e-8).sqrt()


def test_correlation_and_its_gradient_are_the_masked_ncc_of_the_bands() -> None:
    generator = torch.Generator().manual_seed(5)
    section = torch.rand(3, 1, 24, 30, generator=generator, dtype=torch.float64)
    atlas = torch.rand(3, 1, 24, 30, generator=generator, dtype=torch.float64)
    weight = (torch.rand(3, 1, 24, 30, generator=generator, dtype=torch.float64) > 0.3).double()

    def pooled(image: torch.Tensor, width: int) -> torch.Tensor:
        return torch.nn.functional.avg_pool2d(image, width, 1, width // 2, count_include_pad=False)

    def direct(image: torch.Tensor) -> torch.Tensor:
        own = section - pooled(section * weight, 9) / pooled(weight, 9).clamp_min(0.1)
        band = image - pooled(image * weight, 9) / pooled(weight, 9).clamp_min(0.1)
        scores = [
            _masked_ncc(own, band, weight),
            _masked_ncc(pooled(own, 3), pooled(band, 3), weight),
        ]
        return torch.stack(scores).mean(dim=0)

    moving = atlas.clone().requires_grad_(True)
    found = stackfit.losses.correlation(section, moving, weight, blurs=(1, 3), high_pass=9)
    (found_grad,) = torch.autograd.grad(found.sum(), moving)
    expected_input = atlas.clone().requires_grad_(True)
    expected = direct(expected_input)
    (expected_grad,) = torch.autograd.grad(expected.sum(), expected_input)
    assert torch.allclose(found, expected, atol=1e-10)
    assert torch.allclose(found_grad, expected_grad, atol=1e-10)
    reference = stackfit.losses.CorrelationReference(section, weight, blurs=(1, 3), high_pass=9)
    assert torch.allclose(reference.correlation(atlas), expected.detach(), atol=1e-10)


def test_ordered_slack_is_zero_on_the_best_path_and_the_extra_cost_elsewhere() -> None:
    generator = np.random.default_rng(4)
    cost = generator.random((5, 6))
    positions = np.arange(6.0)
    options = {"spacing_mm": 1.0, "spacing_weight": 0.5}
    chosen = stackfit.ordered_choice(cost, positions, **options)
    slack = stackfit.ordered_slack(cost, positions, **options)
    assert np.allclose(slack[np.arange(5), chosen], 0.0)
    assert (slack >= -1e-9).all()
    for i, k in [(0, 0), (2, 4), (4, 5)]:
        if not np.isfinite(slack[i, k]):
            continue
        forced = cost.copy()
        forced[i] = np.inf
        forced[i, k] = cost[i, k]
        path = stackfit.ordered_choice(forced, positions, **options)
        steps = np.diff(positions[path])
        total = cost[np.arange(5), path].sum() + 0.5 * np.square(steps - 1.0).sum()
        best_steps = np.diff(positions[chosen])
        best = cost[np.arange(5), chosen].sum() + 0.5 * np.square(best_steps - 1.0).sum()
        assert np.isclose(slack[i, k], total - best)


def test_two_pass_search_refits_near_the_coarse_path_and_extends_the_sizes() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=25.0)
        candidates = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
        search = stackfit.DepthSearchSettings(
            scales=(0.6, 0.7), coarse_um=50.0, window_mm=0.05, slack_floor=0.0, slack=0.0
        )
        found = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=candidates,
            settings=replace(SEARCH, iterations=20),
            search=search,
        )
        assert found.coarse_scales and max(found.coarse_scales) > 0.7
        assert set(found.scales) <= set(found.coarse_scales)
        assert np.all(np.diff(found.positions_mm) > 0)
        loss = found.kept.loss
        assert (
            np.isinf(loss).any() and np.isfinite(loss[np.arange(len(sections)), found.choice]).all()
        )
        single = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=candidates,
            settings=replace(SEARCH, iterations=20),
            search=replace(search, coarse_um=None),
        )
        assert not single.coarse_scales and np.isfinite(single.kept.loss).all()


def test_the_ordered_cost_counts_the_spacing_the_choice_makes() -> None:
    cost = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    positions = np.array([0.0, 1.0, 3.0])
    options = {"spacing_mm": 1.0, "spacing_weight": 2.0}
    choice = stackfit.ordered_choice(cost, positions, **options)
    found = stackfit.ordered_cost(cost, positions, choice, **options)
    steps = np.diff(positions[choice])
    expected = cost[np.arange(3), choice].sum() + 2.0 * np.square(steps - 1.0).sum()
    assert np.isclose(found, expected)
    assert stackfit.ordered_cost(cost, positions, [2, 1, 0]) == np.inf


def test_a_fit_started_from_earlier_fits_keeps_them_and_a_zero_map_starts_on_the_centre() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        options = {"positions_mm": [0.15, 0.2], "settings": replace(SEARCH, iterations=30)}
        first = stackfit.fit_at_planes(sections, images, sampler, **options)
        held = first.linear.copy()
        held[0, 1] = 0.0
        still = replace(SEARCH, iterations=0)
        again = stackfit.fit_at_planes(
            sections, images, sampler, positions_mm=[0.15, 0.2], settings=still, start=held
        )
        cold = stackfit.fit_at_planes(
            sections, images, sampler, positions_mm=[0.15, 0.2], settings=still
        )
        assert np.allclose(again.linear[1:], first.linear[1:], rtol=0.02, atol=0.5)
        assert np.allclose(again.linear[0, 1], cold.linear[0, 1], atol=1e-3)


def test_a_long_fit_tells_its_progress_on_standard_error(capsys: Any) -> None:
    from unittest import mock

    from langslice.engines.stackfit import search

    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        with mock.patch.object(
            search, "TELLING", search.TELLING.__class__(every_s=0.0, quiet_s=0.0)
        ):
            stackfit.fit_at_planes(
                sections,
                images,
                sampler,
                positions_mm=[0.1, 0.15, 0.2],
                pairs_per_batch=4,
                settings=replace(SEARCH, iterations=5),
            )
        told = capsys.readouterr().err.splitlines()
        lines = [line for line in told if line.startswith("[stackfit] fit_at_planes")]
        assert "9 pairs of 3 sections" in lines[0] and "3 batches of 5 steps" in lines[0]
        assert any("batch 2/3" in line and "s left" in line for line in lines)
        assert lines[-1].startswith("[stackfit] fit_at_planes: done, 3 batches")


def test_one_depth_with_several_pitches_is_one_candidate_per_pitch() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        fits = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=0.15,
            pitch_deg=[-2.0, 0.0, 2.0],
            settings=replace(SEARCH, iterations=5),
        )
        assert fits.loss.shape == (3, 3)


def test_the_pooled_paths_weigh_a_broad_valley_over_a_sharp_minimum() -> None:
    positions = np.arange(7.0)
    sharp = np.ones((3, 7))
    broad = np.ones((3, 7))
    for i in range(3):
        sharp[i, 2 * i + 1] = 0.0
        broad[i, 2 * i : 2 * i + 3] = 0.03
    options = {"spacing_mm": 1.0, "spacing_weight": 0.0}
    hard = [stackfit.ordered_pool(cost, positions, tau=0.0, **options) for cost in (sharp, broad)]
    soft = [stackfit.ordered_pool(cost, positions, tau=0.2, **options) for cost in (sharp, broad)]
    assert hard[0].free_energy < hard[1].free_energy
    assert soft[1].free_energy < soft[0].free_energy
    for pooled, cost in zip(soft, (sharp, broad), strict=True):
        assert np.allclose(pooled.marginals.sum(axis=1), 1.0)
        choice = stackfit.ordered_choice(cost, positions, **options)
        assert pooled.free_energy <= stackfit.ordered_cost(cost, positions, choice, **options)
    assert np.allclose(hard[0].expected_mm, [1.0, 3.0, 5.0])
    assert (soft[1].spread_mm > 0).all() and np.allclose(hard[1].spread_mm, 0.0)
    near_zero = stackfit.ordered_pool(sharp, positions, tau=1e-4, **options)
    assert np.isclose(near_zero.free_energy, hard[0].free_energy, atol=1e-3)


def test_a_depth_search_reports_its_close_sizes_and_keeps_every_choice() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        search = stackfit.DepthSearchSettings(
            scales=(0.98, 1.0, 1.02),
            extend=0,
            coarse_um=None,
            tie_per_section=1.0,
            tie_z=1e9,
            pool_tau=0.01,
        )
        found = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=[0.0, 0.1, 0.2, 0.25],
            settings=replace(SEARCH, iterations=20),
            search=search,
        )
        assert len(found.choices) == len(found.scales)
        assert found.choice.tolist() == found.choices[found.scales.index(found.scale)].tolist()
        assert {tie.label for tie in found.ties} == set(found.scales) - {found.scale}
        assert all(tie.extra >= 0 for tie in found.ties)


def test_a_held_start_keeps_where_the_section_lies_and_a_brain_start_recentres() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section("s1.png")
        moved = section.fit_to_native.copy()
        moved[:, 2] += [25.0, -15.0]
        assert job.write([section.transform_from(moved)]).ok
        sections = [job.section("s1.png")]
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        tissue = images.tissue[0, 0].numpy()
        fit_xy = images.fit_xy[0].numpy()
        centre = (tissue[..., None] * fit_xy).sum(axis=(0, 1)) / tissue.sum()
        lies = moved[:, :2] @ centre + moved[:, 2]
        found = {}
        for start in ("held", "brain"):
            fits = stackfit.fit_at_planes(
                sections,
                images,
                sampler,
                positions_mm=[sections[0].position_mm],
                settings=replace(SEARCH, iterations=0, start_from=start),
            )
            matrix = fits.linear[0, 0]
            found[start] = matrix[:, :2] @ centre + matrix[:, 2]
        assert np.abs(found["held"] - lies).max() < 0.5
        assert np.abs(found["brain"] - lies).max() > 5.0
