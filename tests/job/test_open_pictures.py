"""Pictures a script asks for in full: every option of look's overlay on a
section's overlay, the section unwarped under its borders, region names, and
sheets of any size."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

pytestmark = pytest.mark.slow

SECTION = "s0.png"


def test_an_overlay_takes_looks_options_names_regions_and_draws_the_section_unwarped() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        plain = section.overlay(resolution=400)
        faint = section.overlay(resolution=400, atlas_opacity=0.0, highlight=["STR"])
        assert plain.image.width == faint.image.width
        assert not np.array_equal(np.asarray(faint.image), np.asarray(plain.image))
        named = section.overlay(resolution=400, acronyms=True)
        assert not np.array_equal(np.asarray(named.image), np.asarray(plain.image))
        in_cortex = section.overlay(resolution=400, regions=["CTX"])
        in_striatum = section.overlay(resolution=400, regions=["STR"])
        assert not np.array_equal(np.asarray(in_cortex.image), np.asarray(plain.image))
        assert not np.array_equal(np.asarray(in_cortex.image), np.asarray(in_striatum.image))
        unwarped = section.overlay(resolution=300, space="section", acronyms=True)
        raster = section.raster(long_edge=300)
        assert unwarped.image.width == raster.array.shape[1]
        assert SECTION in unwarped.caption
        only = section.overlay(resolution=300, space="section", regions=["CTX"])
        assert only.image.size == unwarped.image.size
        bare = section.overlay(resolution=300, space="section")

        def changed_pixels(drawn: object) -> int:
            return int((np.asarray(drawn.image) != np.asarray(bare.image)).any(axis=-1).sum())

        assert 0 < changed_pixels(only) < changed_pixels(unwarped)
        striatum = section.overlay(resolution=300, space="section", regions=["STR"])
        assert not np.array_equal(np.asarray(only.image), np.asarray(striatum.image))
        with pytest.raises(RefusedError) as wrong:
            section.overlay(colour="red")
        assert wrong.value.code == RefusalCode.BAD_ARGUMENT
        tiles = [plain, faint, named, unwarped] * 5
        sheet = job.pictures.sheet(tiles, columns=10)
        tile_aspect = plain.image.width / plain.image.height
        assert sheet.image.width / sheet.image.height == pytest.approx(5 * tile_aspect, rel=0.25)
        shown = job.pictures.show([named, unwarped])
        assert shown[1].number == shown[0].number + 1
