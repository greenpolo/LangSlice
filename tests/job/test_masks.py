"""What a fit leaves out, as values a script builds: section masks and atlas
masks from regions, the tissue mask, polygons, brushes and arrays, their
algebra, and the picture that shows both."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.masks import AtlasMask, SectionMask
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"


def test_section_masks_paint_combine_and_carry_from_other_frames() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        empty = SectionMask.empty(section)
        assert empty.shape == (height, width) and empty.fraction == 0.0
        assert SectionMask.full(section).fraction == 1.0
        dab = SectionMask.from_brush(
            section, [[width / 2, height / 2]], radius_um=5 * section.spacing_um
        )
        assert dab.inside[height // 2, width // 2] and not dab.inside[0, 0]
        assert 0 < dab.fraction < 0.05
        box = [[0, 0], [width / 2, 0], [width / 2, height / 2], [0, height / 2]]
        quarter = SectionMask.from_polygon(section, box)
        assert quarter.inside[2, 2] and not quarter.inside[-2, -2]
        assert abs(quarter.fraction - 0.25) < 0.05
        both = quarter | dab
        assert both.fraction > quarter.fraction
        assert (both - dab).fraction < both.fraction
        assert (~empty).fraction == 1.0
        assert dab.dilate(10 * section.spacing_um).fraction > dab.fraction
        assert dab.erode(2 * section.spacing_um).fraction < dab.fraction
        erased = quarter.erase([[2, 2]], radius_um=1.5 * section.spacing_um)
        assert not erased.inside[2, 2]
        raster = section.raster(long_edge=64, oriented=False)
        drawn_there = np.zeros(raster.array.shape[:2], dtype=bool)
        drawn_there[: raster.array.shape[0] // 2] = True
        carried = SectionMask.from_array(section, drawn_there, grid=raster)
        assert 0.3 < carried.fraction < 0.7
        back = carried.on(raster)
        assert back.shape == drawn_there.shape
        assert np.mean((back >= 0.5) == drawn_there) > 0.95
        tissue = SectionMask.tissue(section)
        assert tissue.shape == (height, width) and 0 < tissue.fraction < 1
        rows, cols = np.mgrid[0:height, 0:width]
        radius_sq = (rows - height / 2) ** 2 + (cols - width / 2) ** 2
        disk = radius_sq < (min(height, width) / 4) ** 2
        hole = radius_sq < (min(height, width) / 8) ** 2
        ring = np.where(disk & ~hole, 200.0, 0.0)
        filled = SectionMask.tissue(section, signal=ring)
        holed = SectionMask.tissue(section, signal=ring, fill_holes=False)
        assert filled.inside[height // 2, width // 2] and not holed.inside[height // 2, width // 2]
        assert 0.5 * hole.mean() < filled.fraction - holed.fraction < 1.2 * hole.mean()
        own = SectionMask.tissue(section, signal=np.where(disk, 200.0, 0.0))
        assert abs(own.fraction - disk.mean()) < 0.05
        with pytest.raises(RefusedError) as unknown:
            SectionMask.tissue(section, no_such_setting=1)
        assert unknown.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as wrong:
            SectionMask.from_array(section, np.zeros((3, 3)))
        assert wrong.value.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_a_region_mask_on_the_section_and_on_the_atlas_cover_the_same_anatomy() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        regions = job.atlas.regions("CTX")
        on_section = SectionMask.from_regions(section, regions)
        assert 0 < on_section.fraction < 1
        atlas = AtlasMask.from_regions(regions)
        tight = atlas.on(section)
        wide = atlas.dilate(100.0).on(section)
        assert tight.any() and wide.sum() > tight.sum()
        labels = np.asarray(section.plane.sample("annotation")).reshape(tight.shape)
        assert np.array_equal(tight, np.isin(labels, regions.ids))
        assert np.array_equal((~atlas).on(section), ~tight)
        hole = AtlasMask.from_regions(regions).erase(section, [[0, 0]], radius_um=1e9)
        assert not hole.on(section).any()
        painted = AtlasMask.from_brush(section, [[5, 5]], radius_um=200.0)
        assert painted.on(section)[5, 5] and painted.section_id == SECTION
        joined = atlas | painted
        assert joined.on(section).sum() >= tight.sum()
        picture = job.pictures.masks(section, on_section, joined)
        assert picture.number is None and SECTION in picture.caption
        assert job.pictures.show(picture)[0].number is not None
        other = job.section("s1.png")
        with pytest.raises(RefusedError) as elsewhere:
            painted.on(other)
        assert elsewhere.value.code == RefusalCode.PRECONDITION
        columns = tight.shape[1]
        left_on_plane = AtlasMask.from_regions(job.atlas.regions("CTX:left")).on(section)
        right_on_plane = AtlasMask.from_regions(job.atlas.regions("CTX:right")).on(section)
        left_columns = np.nonzero(left_on_plane.any(axis=0))[0]
        right_columns = np.nonzero(right_on_plane.any(axis=0))[0]
        assert left_columns.min() >= columns // 2 and right_columns.max() < columns // 2
        assert np.array_equal(left_on_plane | right_on_plane, tight)
        left_on_section = SectionMask.from_regions(section, job.atlas.regions("CTX:left"))
        right_on_section = SectionMask.from_regions(section, job.atlas.regions("CTX:right"))
        assert not np.any(left_on_section.inside & right_on_section.inside)
        fit_xy = np.argwhere(left_on_section.inside)[::40][:, ::-1].astype(float)
        across_um = section.transform_points(fit_xy, src="fixed", dst="atlas_um")[:, 2]
        assert np.mean(across_um > (columns / 2 - 0.5) * 50.0) > 0.95


@pytest.mark.slow
def test_a_fit_takes_a_scripts_section_mask_and_atlas_mask() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        plain = elastix(section)[0]
        left_half = [[0, 0], [width / 2, 0], [width / 2, height], [0, height]]
        masked = elastix(section, fixed_mask=SectionMask.from_polygon(section, left_half))[0]
        assert not np.allclose(plain.matrix, masked.matrix)
        as_array = elastix(section, fixed_mask=SectionMask.from_polygon(section, left_half).inside)[
            0
        ]
        assert np.allclose(as_array.matrix, masked.matrix)
        rows, cols = section.plane.grid_shape
        painted = AtlasMask.from_brush(
            section, [[cols / 2, rows / 2]], radius_um=0.25 * cols * min(section.plane.px_um)
        )
        atlas_masked = elastix(section, moving_mask=~painted)[0]
        assert not np.allclose(plain.matrix, atlas_masked.matrix)
        other = job.section("s1.png")
        foreign = elastix(other, fixed_mask=SectionMask.empty(section))
        assert not foreign and foreign.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
        wrong = elastix(section, fixed_mask=np.zeros((3, 3)))
        assert not wrong and wrong.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
        named = elastix(section, fixed_mask="none")
        assert not named and named.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT


def test_a_masks_polarity_reaches_the_fit_as_what_is_compared() -> None:
    from langslice.engines.registration import _fixed_mask, _moving_mask

    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        left_half = [[0, 0], [width / 2, 0], [width / 2, height], [0, height]]
        weights = _fixed_mask(SectionMask.from_polygon(section, left_half), section)
        assert (
            weights[height // 2, width // 4] == 1.0 and weights[height // 2, 3 * width // 4] == 0.0
        )
        assert _fixed_mask(None, section) is None
        rows, cols = section.plane.grid_shape
        painted = AtlasMask.from_brush(section, [[cols / 2, rows / 2]], radius_um=300.0)
        compared = _moving_mask(painted, section, section.slice_plane)
        assert compared[rows // 2, cols // 2] and not compared[0, 0]
        left_out = _moving_mask(~painted, section, section.slice_plane)
        assert not left_out[rows // 2, cols // 2] and left_out[0, 0]


def test_pieces_joined_by_a_thin_bridge_split_with_split_um_and_keep_every_tissue_pixel() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.sections[0]
        width, height = section.fixed_size
        y, x = np.mgrid[0:height, 0:width]
        radius = min(width, height) // 6
        left = (x - width // 3) ** 2 + (y - height // 2) ** 2 <= radius**2
        right = (x - 2 * width // 3) ** 2 + (y - height // 2) ** 2 <= radius**2
        bridge = (abs(y - height // 2) <= 1) & (x > width // 3) & (x < 2 * width // 3)
        tissue = (left | right | bridge).astype(np.float32)
        area_mm2 = float(left.sum()) * (section.spacing_um / 1000.0) ** 2
        least = 0.2 * area_mm2
        joined = SectionMask.pieces(section, tissue=tissue, min_area_mm2=least)
        assert len(joined) == 1
        split = SectionMask.pieces(
            section, tissue=tissue, min_area_mm2=least, split_um=4 * section.spacing_um
        )
        assert len(split) == 2
        together = sum(piece.inside.astype(int) for piece in split)
        assert together.max() == 1 and np.array_equal(together > 0, tissue > 0)


def test_section_mask_hull_closes_a_ring_outline() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        rows, cols = np.mgrid[0:height, 0:width]
        radius_sq = (rows - height / 2) ** 2 + (cols - width / 2) ** 2
        outer = (min(height, width) / 3) ** 2
        ring = (radius_sq < outer) & (radius_sq > outer / 4)
        speck = np.zeros_like(ring)
        speck[2:4, 2:4] = True
        broken = SectionMask.from_array(section, ring | speck)
        assert not broken.inside[height // 2, width // 2]
        hull = broken.hull()
        assert hull.inside[height // 2, width // 2] and not hull.inside[3, 3]
        assert hull.inside[ring].all()
        assert hull.fraction > broken.fraction


@pytest.mark.slow
def test_marked_damage_is_an_atlas_mask_a_fit_of_your_own_can_use() -> None:
    from langslice.job.masks import damage_margin_um, damage_marked, damage_zone

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        assert damage_marked(section) is None and damage_zone(section) is None
        assert not AtlasMask.damage(section).on(section).any()
        assert job.mark_damage(section, ["CTX:left"], note="lost")["status"] == "ok"
        section = job.section(SECTION)
        marked = AtlasMask.damage(section).on(section)
        expected = AtlasMask.from_regions(job.atlas.regions("CTX:left")).on(section)
        assert marked.any() and np.array_equal(marked, expected)
        assert np.array_equal(damage_marked(section), marked)
        zone = damage_zone(section)
        assert zone is not None and zone.sum() > marked.sum() and not np.any(marked & ~zone)
        grown = AtlasMask.damage(section).dilate(damage_margin_um(section)).on(section)
        assert np.array_equal(zone, grown)
        assert np.array_equal((~AtlasMask.damage(section)).on(section), ~marked)
