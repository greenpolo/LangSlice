"""One-sided regions ("CTX:left") on atlas images."""

from __future__ import annotations

import numpy as np

from tests.slab_job import POSITIONS, slab_job


def test_a_one_sided_region_paints_one_hemisphere_of_an_atlas_image() -> None:
    with slab_job(positions=POSITIONS) as job:
        both = job.atlas.volume(job.atlas.add_image("both", regions={"CTX": 1.0}))
        left = job.atlas.volume(job.atlas.add_image("left", regions={"CTX:left": 1.0}))
        right = job.atlas.volume(job.atlas.add_image("right", regions={"CTX:right": 1.0}))
        assert 0 < int(left.sum()) < int(both.sum())
        assert not np.any((left > 0) & (right > 0))
        assert np.array_equal((left > 0) | (right > 0), both > 0)
        left_columns = np.nonzero((left > 0).any(axis=(0, 1)))[0]
        right_columns = np.nonzero((right > 0).any(axis=(0, 1)))[0]
        assert left_columns.min() >= both.shape[2] / 2.0 - 1
        assert right_columns.max() <= both.shape[2] / 2.0
        assert left_columns.mean() > right_columns.mean()
