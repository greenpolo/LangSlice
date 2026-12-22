"""``ctx.writes.add_image`` takes the section's own ``Image`` (``section.image()``,
``section.raster()``) as well as a working-grid array, so an image read, changed and handed back
keeps its grey levels and orientation instead of saturating."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from tests.slab_job import POSITIONS, slab_job

FIRST = next(iter(POSITIONS))
TURNED = {name: {"flip": True, "rotation_deg": 90} for name in POSITIONS}


@pytest.mark.parametrize("orientation", [None, TURNED], ids=["as filed", "turned and flipped"])
def test_a_sections_image_handed_back_keeps_its_grey_levels_and_orientation(
    orientation: dict[str, dict[str, object]] | None,
) -> None:
    with slab_job(positions=POSITIONS, orientation=orientation) as job:
        section = job.section(FIRST)
        image = section.image()
        writes = job.context.writes
        writes.add_image(FIRST, "again", image)
        writes.add_image(FIRST, "file_rgb", section.raster(oriented=False))
        writes.add_image(FIRST, "oriented_rgb", section.raster())
        given = np.asarray(image.array)
        for name in ("again", "file_rgb", "oriented_rgb"):
            back = np.asarray(job.section(FIRST).image(name).array)
            assert back.shape == given.shape
            assert np.abs(back - given).mean() < 2.0, name
            assert np.corrcoef(back.ravel(), given.ravel())[0, 1] > 0.98, name


def test_grey_levels_past_one_in_an_array_are_refused_not_saturated() -> None:
    with slab_job() as job:
        section = job.section(FIRST)
        working = np.asarray(section.raster(raw=True, oriented=False).array)[..., 0]
        with pytest.raises(RefusedError) as refused:
            job.context.writes.add_image(FIRST, "levels", working.astype(np.float32))
        assert refused.value.code == RefusalCode.BAD_ARGUMENT
        assert "Divide" in str(refused.value)
        with pytest.raises(RefusedError) as volume:
            job.context.writes.add_image(FIRST, "plane", job.atlas.reslice(section.slice_plane))
        assert volume.value.code == RefusalCode.BAD_ARGUMENT
        assert "millimetres" in str(volume.value)
