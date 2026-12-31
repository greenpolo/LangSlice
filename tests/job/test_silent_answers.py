"""Answers that must not change without a word: region ids through a prepared
fit and atlas masks at a candidate plane."""

from __future__ import annotations

import numpy as np
import pytest

from langslice import AtlasMask
from langslice.core.atlas.planes import SlicePlane
from langslice.core.refusal import RefusalCode, RefusedError
from tests.allen_slab import in_region, plane_labels, plane_of
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"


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
