"""A section mask is used as its bool pixels, and a bool array does wherever a mask does
(dogfood: 55 agent scripts wrapped arrays with `SectionMask.from_array`, 32 unwrapped `.inside`)."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.masks import SectionMask
from tests.slab_job import POSITIONS, slab_job

SECTION = "s1.png"


def test_a_mask_reads_as_bool_pixels_and_combines_with_plain_arrays() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        image = np.asarray(section.image("preprocessed"))
        tissue = SectionMask.from_array(section, image < 200.0)
        assert np.asarray(tissue).dtype == bool and np.asarray(tissue).shape == image.shape
        assert image[tissue].size == np.count_nonzero(tissue) == int(tissue.inside.sum())
        assert tissue[0, 0] == tissue.inside[0, 0]
        left = np.zeros(image.shape, bool)
        left[:, : image.shape[1] // 2] = True
        both = tissue & left
        assert isinstance(both, SectionMask)
        assert np.array_equal(np.asarray(both), tissue.inside & left)
        assert np.array_equal(np.asarray(left | tissue), tissue.inside | left)
        assert np.array_equal(np.asarray(tissue - left), tissue.inside & ~left)
        assert np.array_equal(np.logical_not(tissue), ~tissue.inside)
        with pytest.raises(RefusedError) as refused:
            tissue | np.ones((3, 3), bool)
        assert refused.value.code == RefusalCode.BAD_ARGUMENT
