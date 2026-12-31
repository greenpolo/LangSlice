"""Answers that must not change without a word: the caller's tissue at every
resolution, region ids through a prepared fit, the best of several starts
whatever the batch, a loss weight given in the settings, merged regions'
members, and atlas masks at a candidate plane."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from langslice import AtlasMask
from langslice.core.atlas.planes import SlicePlane
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import stackfit
from langslice.engines.stackfit.search import SEARCH
from langslice.job.section import Section
from tests.allen_slab import in_region, plane_labels, plane_of
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"


def quadrant(section: Section) -> np.ndarray:
    width, height = section.fixed_size
    held = np.zeros((height, width), dtype=np.float32)
    held[: height // 2, : width // 2] = 1.0
    return held


def quadrant_on(section: Section, raster: object) -> np.ndarray:
    width, height = section.fixed_size
    rows, cols = raster.array.shape[:2]
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    to_px = 1.0 / section.spacing_mm
    to_fit = np.diag([to_px, to_px, 1.0]) @ raster.affine
    fit = np.stack([x, y, np.ones_like(x)], axis=-1) @ to_fit.T
    return (fit[..., 0] < width / 2) & (fit[..., 1] < height / 2)


def disagreement(images: stackfit.StackImages, sections: list[Section]) -> list[float]:
    found = []
    for i, (section, raster) in enumerate(zip(sections, images.rasters, strict=True)):
        rows, cols = raster.array.shape[:2]
        read = images.tissue[i, 0, :rows, :cols].numpy() > 0.5
        found.append(float((read != quadrant_on(section, raster)).mean()))
    return found


def test_the_callers_tissue_is_read_at_every_resolution() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = job.sections
        given = {section.id: quadrant(section) for section in sections}
        fine = stackfit.StackImages.read(sections, um_per_px=50.0, tissue=given)
        coarse = fine.at(sections, 100.0)
        assert coarse.rasters[0].array.shape[0] < fine.rasters[0].array.shape[0]
        for images in (fine, coarse):
            assert max(disagreement(images, sections)) < 0.03
            assert 0.15 < float(images.tissue[images.valid > 0].mean()) < 0.35
        called = stackfit.StackImages.read(
            sections,
            um_per_px=50.0,
            tissue=lambda section, raster: quadrant_on(section, raster).astype(np.float32),
        )
        assert max(disagreement(called, sections)) == 0.0
        listed = stackfit.StackImages.read(
            sections, um_per_px=50.0, tissue=[given[section.id] for section in sections]
        )
        assert torch.equal(listed.tissue, fine.tissue)
        with pytest.raises(RefusedError) as one_array:
            stackfit.StackImages.read(sections, um_per_px=50.0, tissue=quadrant(sections[0]))
        assert one_array.value.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_region_ids_come_through_a_reslice_and_a_resample_exactly() -> None:
    from langslice.core.geometry.registration import resampled

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        large = np.array([182305693, 182305697, 182305701, 7], dtype=np.int64)
        shape = job.atlas.shape
        volume = large[(np.arange(int(np.prod(shape))) % len(large)).reshape(shape)]
        plane = section.slice_plane
        painted = job.atlas.reslice(plane, volume)
        labels = job.atlas.reslice(plane, "annotation")
        fixed = section.image()
        on_section = [
            resampled(held, section.transform(plane), fixed, order=0) for held in (painted, labels)
        ]
        assert set(np.unique(on_section[0]).tolist()) - {0} == set(large.tolist())
        assert on_section[0].dtype == np.int64
        found = np.unique(on_section[1])
        assert set(found.tolist()) <= set(np.unique(plane_labels(plane_of(section.position_mm))))
        assert in_region(found, "CTX").any() and in_region(found, "STR").any()


@pytest.mark.slow
def test_the_best_start_and_the_settings_weight_hold_whatever_the_batch() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        turned = replace(SEARCH, iterations=20, turns_deg=(90.0, 0.0))
        losses = [
            stackfit.fit_at_planes(
                sections,
                images,
                sampler,
                positions_mm=[0.15],
                settings=turned,
                pairs_per_batch=size,
            ).loss
            for size in (1, 2, 6)
        ]
        assert np.allclose(losses[0], losses[1]) and np.allclose(losses[0], losses[2])
        plain = stackfit.fit_at_planes(
            sections, images, sampler, positions_mm=[0.15], settings=replace(SEARCH, iterations=5)
        ).loss
        outline_only = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=[0.15],
            settings=replace(SEARCH, iterations=5, template_weight=0.0),
        ).loss
        assert not np.allclose(plain, outline_only)
        one_start = {
            turn: stackfit.fit_at_planes(
                sections,
                images,
                sampler,
                positions_mm=[0.15],
                settings=replace(SEARCH, iterations=20, turns_deg=(turn,)),
            ).loss
            for turn in (90.0, 0.0)
        }
        assert np.allclose(losses[0], np.minimum(one_start[90.0], one_start[0.0]))
        other_order = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=[0.15],
            settings=replace(SEARCH, iterations=20, turns_deg=(0.0, 90.0)),
        ).loss
        assert np.allclose(other_order, losses[0])


def test_merged_regions_keep_their_members_through_unions_and_classes() -> None:
    with slab_job(positions=POSITIONS) as job:
        atlas = job.atlas
        both = atlas.regions(["STR", "TH"]).merged("deep")
        joined = both | atlas.regions("HY")
        assert set(joined.ids.tolist()) >= set(atlas.regions(["STR", "TH", "HY"]).ids.tolist())
        labels = np.array([atlas.regions(name).ids[0] for name in ("STR", "TH", "HY", "CTX")])
        member = joined.member_of(labels)
        assert member.tolist() == [1, 1, 2, 0]
        assert (joined - both).names == atlas.regions("HY").names


@pytest.mark.slow
def test_an_atlas_mask_is_read_at_the_candidate_plane() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        far = job.atlas.planes(1.4)
        thalamus = AtlasMask.from_regions(job.atlas.regions("TH"))
        here = in_region(plane_labels(plane_of(section.position_mm)), "TH")
        assert here.any() and np.array_equal(thalamus.on(section), here)
        assert np.array_equal(
            thalamus.on(section, far), in_region(plane_labels(plane_of(1.4)), "TH")
        )
        painted = AtlasMask.from_brush(section, [[5, 5]], radius_um=200.0)
        elsewhere = elastix(section, at=SlicePlane(0.2), moving_mask=~painted)
        assert not elsewhere and elsewhere.failed[0].refusal.code == RefusalCode.PRECONDITION
        regions = ~AtlasMask.from_regions(job.atlas.regions("STR"))
        assert elastix(section, at=SlicePlane(0.2), moving_mask=regions)
        with pytest.raises(RefusedError) as other_section:
            painted.on(job.section("s1.png"))
        assert other_section.value.code == RefusalCode.PRECONDITION
        with pytest.raises(RefusedError) as other_plane:
            painted.on(section, far)
        assert other_plane.value.code == RefusalCode.PRECONDITION


def test_masks_painted_on_two_sections_do_not_combine() -> None:
    with slab_job(positions=POSITIONS) as job:
        first = AtlasMask.from_brush(job.section(SECTION), [[5, 5]], radius_um=200.0)
        second = AtlasMask.from_brush(job.section("s1.png"), [[5, 5]], radius_um=200.0)
        with pytest.raises(RefusedError) as joined:
            first | second
        assert joined.value.code == RefusalCode.BAD_ARGUMENT
        regions = AtlasMask.from_regions(job.atlas.regions("STR"))
        assert (first | regions).section_id == SECTION
