"""An atlas image painted from region values (``job.atlas.add_image(regions=)``), and the values
read back from the sections where they lie (``job.atlas.region_means``)."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from tests.slab_job import POSITIONS, slab_job

SECTION = "s1.png"


def test_a_painted_image_holds_each_regions_value_a_later_entry_over_an_earlier() -> None:
    with slab_job(positions=POSITIONS) as job:
        job.atlas.add_image("painted", regions={"root": 0.2, "CTX": 1.0}, outside=0.05)
        painted = np.asarray(job.atlas.volume("painted"))
        labels = np.asarray(job.atlas.volume("annotation"))
        cortex = np.isin(labels, job.atlas.regions("CTX").ids)
        brain = np.isin(labels, job.atlas.regions("root").ids)
        assert cortex.any() and (brain & ~cortex).any()
        assert np.allclose(painted[cortex], 1.0)
        assert np.allclose(painted[brain & ~cortex], 0.2)
        assert np.allclose(painted[~brain], 0.05)


def test_region_means_pool_every_section_and_paint_an_image_like_the_sections() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = list(job.sections)
        means, counts = job.atlas.region_means(sections, size=96)
        assert means and set(means) == set(counts) and 0 not in means
        each = [job.atlas.region_means([section], size=96) for section in sections]
        for region, number in counts.items():
            held = [(m[region], c[region]) for m, c in each if region in c]
            assert number == sum(c for _m, c in held)
            assert means[region] == pytest.approx(sum(m * c for m, c in held) / number)
        regions = sorted(means)
        swapped = dict(zip(regions, np.roll([means[r] for r in regions], 1).tolist(), strict=True))
        job.atlas.add_image("from_sections", regions=means)
        job.atlas.add_image("swapped", regions=swapped)
        space = job.section(SECTION).fixed_space(size=96, moving=("from_sections", "swapped"))
        labelled = space.labels > 0
        stain = space.fixed["preprocessed"][labelled]
        matched = np.corrcoef(stain, space.moving["from_sections"][labelled])[0, 1]
        shuffled = np.corrcoef(stain, space.moving["swapped"][labelled])[0, 1]
        assert matched > 0.2 and matched > shuffled + 0.2


def test_region_means_count_only_the_tissue_given() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        height, width = section.fixed_size[1], section.fixed_size[0]
        none = np.zeros((height, width), dtype=bool)
        assert job.atlas.region_means([section], tissue=[none]) == ({}, {})
        top = none.copy()
        top[: height // 2] = True
        _means, some = job.atlas.region_means([section], tissue=[top])
        _means, every = job.atlas.region_means([section])
        assert 0 < sum(some.values()) < sum(every.values())
        with pytest.raises(RefusedError) as refused:
            job.atlas.region_means([section], tissue=[])
        assert refused.value.code == RefusalCode.BAD_ARGUMENT
