"""Answers that must not change without a word: region ids through a prepared fit."""

from __future__ import annotations

import numpy as np
import pytest

from tests.allen_slab import in_region, plane_labels, plane_of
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
