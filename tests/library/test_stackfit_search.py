"""``langslice.engines.stackfit`` search pieces: class shares from the sampler,
the stain a class map explains, every section fitted at candidate planes at
once, and one candidate per section chosen in cutting order."""

from __future__ import annotations

from dataclasses import replace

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
        whole = SectionMask.outside_tissue(section)
        assert np.all(pieces[0].weights <= whole.weights + 1e-6)
        found = section.coverage(job.atlas.regions(["CTX", "STR"]))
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
