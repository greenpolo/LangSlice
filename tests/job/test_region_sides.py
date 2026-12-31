"""One-sided regions ("CTX:left") on atlas images."""

from __future__ import annotations

import numpy as np

from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, slab_job

SECTION = "s0.png"


def midline_um(job: object) -> float:
    """The atlas's midline across its third axis in micrometres: an ``asr``
    atlas's index along that axis grows toward the animal's left, voxel ``i``'s
    centre at ``i`` times the resolution, the midline between the two halves."""
    columns = job.atlas.volume("annotation").shape[2]
    return (columns / 2.0 - 0.5) * AllenSlab.resolution[2]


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
