"""What a fit leaves out, as values a script builds: section masks and atlas
masks from regions, the tissue mask, polygons, brushes and arrays, their
algebra, and the picture that shows both."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, Refused
from langslice.plugin_api import AtlasMask, SectionMask
from tests.synthetic_job import POSITIONS, synthetic_job

SECTION = "s0.png"


def test_section_masks_paint_combine_and_carry_from_other_frames() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fit_size
        empty = SectionMask.empty(section)
        assert empty.shape == (height, width) and empty.excluded_fraction == 0.0
        dab = SectionMask.from_brush(
            section, [[width / 2, height / 2]], radius_um=5 * section.fit_um_per_px
        )
        assert dab.left_out[height // 2, width // 2] and not dab.left_out[0, 0]
        assert 0 < dab.excluded_fraction < 0.05
        box = [[0, 0], [width / 2, 0], [width / 2, height / 2], [0, height / 2]]
        quarter = SectionMask.from_polygon(section, box)
        assert quarter.left_out[2, 2] and not quarter.left_out[-2, -2]
        assert abs(quarter.excluded_fraction - 0.25) < 0.05
        both = quarter | dab
        assert both.excluded_fraction > quarter.excluded_fraction
        assert (both - dab).excluded_fraction < both.excluded_fraction
        assert (~empty).excluded_fraction == 1.0
        assert dab.grow(10 * section.fit_um_per_px).excluded_fraction > dab.excluded_fraction
        assert dab.shrink(2 * section.fit_um_per_px).excluded_fraction < dab.excluded_fraction
        erased = quarter.erase([[2, 2]], radius_um=1.5 * section.fit_um_per_px)
        assert not erased.left_out[2, 2]
        raster = section.raster(long_edge=64, oriented=False)
        drawn_there = np.zeros(raster.array.shape[:2], dtype=bool)
        drawn_there[: raster.array.shape[0] // 2] = True
        carried = SectionMask.from_array(section, drawn_there, grid=raster)
        assert 0.3 < carried.excluded_fraction < 0.7
        kept = SectionMask.from_array(section, np.ones((height, width), bool), invert=True)
        assert kept.excluded_fraction == 0.0
        tissue = SectionMask.outside_tissue(section)
        assert tissue.shape == (height, width)
        with pytest.raises(Refused) as wrong:
            SectionMask.from_array(section, np.zeros((3, 3)))
        assert wrong.value.code == RefusalCode.BAD_ARGUMENT


def test_a_region_mask_on_the_section_and_on_the_atlas_cover_the_same_anatomy() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        section = job.section(SECTION)
        regions = job.atlas.regions("CTX")
        on_section = SectionMask.from_regions(section, regions)
        assert 0 < on_section.excluded_fraction < 1
        atlas = AtlasMask.from_regions(regions)
        tight = atlas.on(section, margin=False)
        wide = atlas.on(section)
        assert tight.any() and wide.sum() > tight.sum()
        labels = np.asarray(section.plane.sample("annotation")).reshape(tight.shape)
        assert np.array_equal(tight, np.isin(labels, regions.ids))
        hole = AtlasMask.from_regions(regions).erase(section, [[0, 0]], radius_um=1e9)
        assert not hole.on(section).any()
        painted = AtlasMask.from_brush(section, [[5, 5]], radius_um=200.0)
        assert painted.on(section)[5, 5] and painted.section_id == SECTION
        joined = atlas | painted
        assert joined.on(section).sum() >= wide.sum()
        picture = job.pictures.masks(section, on_section, joined)
        assert picture.number is None and SECTION in picture.caption
        assert job.pictures.show(picture)[0].number is not None
        other = job.section("s1.png")
        with pytest.raises(Refused) as elsewhere:
            painted.on(other)
        assert elsewhere.value.code == RefusalCode.PRECONDITION


def test_a_fit_takes_a_scripts_section_mask_and_atlas_mask() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        section = job.section(SECTION)
        width, height = section.fit_size
        plain = section.fit("elastix_affine")
        left_half = [[0, 0], [width / 2, 0], [width / 2, height], [0, height]]
        masked = section.fit("elastix_affine", mask=SectionMask.from_polygon(section, left_half))
        assert not np.allclose(plain.matrix, masked.matrix)
        rows, cols = section.plane.grid_shape
        painted = AtlasMask.from_brush(
            section, [[cols / 2, rows / 2]], radius_um=0.25 * cols * min(section.plane.px_um)
        )
        atlas_masked = section.fit("elastix_affine", atlas_mask=painted)
        assert not np.allclose(plain.matrix, atlas_masked.matrix)
        other = job.section("s1.png")
        with pytest.raises(Refused) as foreign:
            other.fit("elastix_affine", mask=SectionMask.empty(section))
        assert foreign.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(Refused) as wrong:
            section.fit("elastix_affine", mask=np.zeros((height, width)))
        assert wrong.value.code == RefusalCode.BAD_ARGUMENT
