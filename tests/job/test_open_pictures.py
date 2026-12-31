"""Pictures a script asks for in full: look's overlay options on a section's overlay, the
section unwarped under its borders, and sheets of any size."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusedError
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s0.png"


def test_an_overlay_takes_looks_options_and_draws_the_section_unwarped() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        plain = section.overlay(resolution=400)
        faint = section.overlay(resolution=400, atlas_opacity=0.0, highlight=["STR"])
        assert plain.image.width == faint.image.width
        assert not np.array_equal(np.asarray(faint.image), np.asarray(plain.image))
        alone = section.overlay(resolution=400, highlight=["STR"], highlight_only=True)
        assert not np.array_equal(np.asarray(alone.image), np.asarray(faint.image))
        unwarped = section.overlay(resolution=300, space="section")
        raster = section.raster(long_edge=300)
        assert unwarped.image.width == raster.array.shape[1]
        assert SECTION in unwarped.caption
        coarse = section.overlay(resolution=300, space="section", depth=2)
        assert coarse.image.size == unwarped.image.size
        assert not np.array_equal(np.asarray(coarse.image), np.asarray(unwarped.image))
        with pytest.raises(RefusedError, match="colour"):
            section.overlay(colour="red")
        with pytest.raises(RefusedError, match="image, images and depth"):
            section.overlay(space="section", highlight=["STR"])
        tiles = [plain, faint, alone, unwarped] * 5
        sheet = job.pictures.sheet(tiles, columns=10)
        tile_aspect = plain.image.width / plain.image.height
        assert sheet.image.width / sheet.image.height == pytest.approx(5 * tile_aspect, rel=0.25)
        shown = job.pictures.show([alone, unwarped])
        assert shown[1].number == shown[0].number + 1
