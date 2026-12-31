"""What a fit leaves out, as arrays a script builds: section masks on the fixed image grid and
atlas masks on the native plane, regions on both, marked damage, tissue pieces, widened and
softened masks, and the picture that shows both."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.masks import (
    damage_margin_um,
    damage_mask,
    damage_zone,
    dilate,
    mask_on,
    mask_weights,
    pieces,
    region_mask,
    taper,
)
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"


def test_section_masks_are_checked_widened_softened_and_carried_to_other_grids() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        um = section.spacing_um
        rows, cols = np.mgrid[0:height, 0:width]
        disk = (rows - height / 2) ** 2 + (cols - width / 2) ** 2 < (min(height, width) / 4) ** 2
        weights = mask_weights(disk.tolist(), section)
        assert weights.dtype == np.float32 and np.array_equal(weights >= 0.5, disk)
        assert np.array_equal(mask_weights(disk * 2.0, section), disk.astype(np.float32))
        wide = dilate(disk, 10 * um, um_per_px=um)
        assert wide.dtype == bool and wide.sum() > disk.sum() and not np.any(disk & ~wide)
        assert dilate(disk, -2 * um, um_per_px=um).sum() < disk.sum()
        assert dilate(weights, 10 * um, um_per_px=um).dtype == np.float32
        soft = taper(disk, 5 * um, um_per_px=um)
        assert soft.dtype == np.float32 and np.all(soft[disk] == 1.0)
        assert 0.0 < soft[~disk].max() < 1.0 and soft[0, 0] == 0.0
        with pytest.raises(RefusedError) as no_width:
            taper(disk, 0.0, um_per_px=um)
        assert no_width.value.code == RefusalCode.BAD_ARGUMENT
        raster = section.raster(long_edge=64, oriented=False)
        there = mask_on(disk, section, raster)
        assert there.shape == raster.array.shape[:2] and 0.0 < there.mean() < 0.5
        found = pieces(section, disk.tolist(), min_area_mm2=0.0)
        assert len(found) == 1 and np.array_equal(found[0], disk)
        with pytest.raises(RefusedError) as wrong:
            mask_weights(np.zeros((3, 3)), section)
        assert wrong.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as not_an_array:
            mask_weights(object(), section)
        assert not_an_array.value.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_a_region_mask_on_the_section_and_on_the_atlas_cover_the_same_anatomy() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        regions = job.atlas.regions("CTX")
        on_section = region_mask(section, regions)
        assert 0 < on_section.mean() < 1
        plane = section.plane
        tight = plane.mask(regions).reshape(plane.grid_shape)
        wide = dilate(tight, 100.0, um_per_px=min(plane.px_um))
        assert tight.any() and wide.sum() > tight.sum()
        labels = np.asarray(plane.sample("annotation")).reshape(tight.shape)
        assert np.array_equal(tight, np.isin(labels, regions.ids))
        picture = job.pictures.masks(section, on_section, wide)
        assert picture.number is None and SECTION in picture.caption
        assert job.pictures.show(picture)[0].number is not None
        with pytest.raises(RefusedError) as off_plane:
            job.pictures.masks(section, on_section, np.zeros((3, 3), bool))
        assert off_plane.value.code == RefusalCode.BAD_ARGUMENT
        columns = tight.shape[1]
        left_on_plane = plane.mask(job.atlas.regions("CTX:left")).reshape(tight.shape)
        right_on_plane = plane.mask(job.atlas.regions("CTX:right")).reshape(tight.shape)
        left_columns = np.nonzero(left_on_plane.any(axis=0))[0]
        right_columns = np.nonzero(right_on_plane.any(axis=0))[0]
        assert left_columns.min() >= columns // 2 and right_columns.max() < columns // 2
        assert np.array_equal(left_on_plane | right_on_plane, tight)
        left_on_section = region_mask(section, job.atlas.regions("CTX:left"))
        right_on_section = region_mask(section, job.atlas.regions("CTX:right"))
        assert not np.any(left_on_section & right_on_section)
        fit_xy = np.argwhere(left_on_section)[::40][:, ::-1].astype(float)
        across_um = section.transform_points(fit_xy, src="fixed", dst="atlas_um")[:, 2]
        assert np.mean(across_um > (columns / 2 - 0.5) * 50.0) > 0.95


@pytest.mark.slow
def test_a_fit_takes_a_scripts_section_mask_and_atlas_mask() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        plain = elastix(section)[0]
        left_half = np.zeros((height, width), bool)
        left_half[:, : width // 2] = True
        masked = elastix(section, fixed_mask=left_half)[0]
        assert not np.allclose(plain.matrix, masked.matrix)
        as_weights = elastix(section, fixed_mask=left_half.astype(np.float32))[0]
        assert np.allclose(as_weights.matrix, masked.matrix)
        rows, cols = section.plane.grid_shape
        y, x = np.mgrid[0:rows, 0:cols]
        middle = (x - cols / 2) ** 2 + (y - rows / 2) ** 2 < (0.25 * cols) ** 2
        atlas_masked = elastix(section, moving_mask=~middle)[0]
        assert not np.allclose(plain.matrix, atlas_masked.matrix)
        other = job.section("s1.png")
        foreign = elastix(other, fixed_mask=np.zeros((3, 3)))
        assert not foreign and foreign.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
        named = elastix(section, fixed_mask="none")
        assert not named and named.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
        regions = elastix(section, moving_mask=job.atlas.regions("CTX"))
        assert not regions and regions.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT


def test_a_masks_polarity_reaches_the_fit_as_what_is_compared() -> None:
    from langslice.engines.registration import _fixed_mask, _moving_mask

    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        left_half = np.zeros((height, width), bool)
        left_half[:, : width // 2] = True
        weights = _fixed_mask(left_half, section)
        assert (
            weights[height // 2, width // 4] == 1.0 and weights[height // 2, 3 * width // 4] == 0.0
        )
        assert _fixed_mask(None, section) is None
        rows, cols = section.plane.grid_shape
        middle = np.zeros((rows, cols), bool)
        middle[rows // 2, cols // 2] = True
        assert _moving_mask(middle) is middle and _moving_mask(None) is None
        with pytest.raises(RefusedError) as wrong:
            _moving_mask([[True]])
        assert wrong.value.code == RefusalCode.BAD_ARGUMENT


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
        joined = pieces(section, tissue=tissue, min_area_mm2=least)
        assert len(joined) == 1
        split = pieces(section, tissue=tissue, min_area_mm2=least, split_um=4 * section.spacing_um)
        assert len(split) == 2
        together = np.sum([piece.astype(int) for piece in split], axis=0)
        assert together.max() == 1 and np.array_equal(together > 0, tissue > 0)


@pytest.mark.slow
def test_marked_damage_is_an_atlas_mask_a_fit_of_your_own_can_use() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        assert not damage_mask(section).any() and not damage_zone(section).any()
        assert job.mark_damage(section, ["CTX:left"], note="lost")["status"] == "ok"
        section = job.section(SECTION)
        plane = section.plane
        marked = damage_mask(section)
        expected = plane.mask(job.atlas.regions("CTX:left")).reshape(plane.grid_shape)
        assert marked.any() and np.array_equal(marked, expected)
        zone = damage_zone(section)
        assert zone.sum() > marked.sum() and not np.any(marked & ~zone)
        grown = dilate(marked, damage_margin_um(section), um_per_px=min(plane.px_um))
        assert np.array_equal(zone, grown)
        assert np.array_equal(damage_mask(section, plane), marked)
