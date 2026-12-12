"""Answers that must not change without a word: the caller's tissue at every
resolution, region ids through a prepared fit, the best of several starts
whatever the batch, a loss weight given in the settings, merged regions'
members, and atlas masks at a candidate plane."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from langslice import AtlasMask, SectionMask, engines
from langslice.core.refusal import RefusalCode, Refused
from langslice.engines import FitPair, stackfit
from langslice.engines.stackfit.search import SEARCH
from langslice.library.section import Section
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

SECTION = "s0.png"


def test_the_callers_tissue_is_read_at_every_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    with synthetic_job(positions=POSITIONS) as job:
        sections = job.sections
        given = {section.id: SectionMask.full(section) for section in sections}

        def refused(*_args: object, **_kwargs: object) -> np.ndarray:
            raise AssertionError("LangSlice's tissue cut ran in place of the caller's")

        monkeypatch.setattr(Section, "tissue_mask", refused)
        fine = stackfit.StackImages.read(sections, um_per_px=50.0, tissue=given)
        coarse = fine.at(sections, 100.0)
        for images in (fine, coarse):
            inside = images.tissue[images.valid > 0]
            assert float(inside.min()) > 0.9
        called = stackfit.StackImages.read(
            sections, um_per_px=50.0, tissue=lambda s, r: np.ones(r.array.shape[:2])
        )
        assert float(called.tissue[called.valid > 0].min()) > 0.9


def test_region_ids_come_through_a_prepared_fit_exactly() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        large = np.array([182305693, 182305697, 182305701, 7], dtype=np.int64)
        seen: list[np.ndarray] = []

        def keep(pair: FitPair) -> np.ndarray:
            rows, cols = pair.prepared.native.shape
            native = large[(np.arange(rows * cols) % len(large)).reshape(rows, cols)]
            seen.append(pair.atlas_on_grid(native))
            seen.append(pair.atlas_on_grid("annotation"))
            return np.zeros((*pair.fixed.shape, 2), dtype=np.float32)

        assert engines.custom(section, keep, detail="coarse")
        assert set(np.unique(seen[0]).tolist()) <= {0, *large.tolist()}
        assert seen[0].dtype == np.int64 and seen[1].dtype == np.int64


def test_the_best_start_and_the_settings_weight_hold_whatever_the_batch() -> None:
    with synthetic_job(positions=POSITIONS) as job:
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


def test_merged_regions_keep_their_members_through_unions_and_classes() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        atlas = job.atlas
        both = atlas.regions(["STR", "TH"]).merged("deep")
        joined = both | atlas.regions("HY")
        assert set(joined.ids.tolist()) >= set(atlas.regions(["STR", "TH", "HY"]).ids.tolist())
        labels = np.array([atlas.regions(name).ids[0] for name in ("STR", "TH", "HY", "CTX")])
        member = joined.member_of(labels)
        assert member.tolist() == [1, 1, 2, 0]
        assert (joined - both).names == atlas.regions("HY").names


def test_an_atlas_mask_is_read_at_the_candidate_plane() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        painted = AtlasMask.from_brush(section, [[5, 5]], radius_um=200.0)
        elsewhere = engines.elastix(section, at=[0.2], atlas_mask=~painted)
        assert not elsewhere and elsewhere.failed[0].refusal.code == RefusalCode.PRECONDITION
        regions = ~AtlasMask.from_regions(job.atlas.regions("STR"))
        assert engines.elastix(section, at=[0.2], atlas_mask=regions)
        with pytest.raises(Refused):
            painted.on(job.section("s1.png"))
