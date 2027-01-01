"""What a fit compares, as arrays a script builds: a section mask on the fixed image grid and an
atlas mask on the native plane reach the method as given (True is compared) and nothing is
written, a mask it cannot read fails its section, marked damage is an atlas mask widened by its
margin, and tissue splits into pieces."""

from __future__ import annotations

from typing import Any

import numpy as np

import langslice
from langslice.job.masks import damage_margin_um
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, place_affine, slab_job

SECTION = "s0.png"


class Seen:
    """A method of the test's own that keeps the masks it is handed and moves nothing."""

    def __init__(self) -> None:
        self.masks: list[tuple[Any, Any]] = []

    def register(self, fixed: Any, moving: Any, **slots: Any) -> Any:
        """The initial transform, as it came."""
        self.masks.append((slots["fixed_mask"], slots["moving_mask"]))
        return langslice.RegistrationResult(slots["initial_transform"], "seen")


def test_a_masks_polarity_reaches_the_method_and_an_unreadable_mask_fails_its_section() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        left = np.tile(np.arange(width) < width // 2, (height, 1))
        middle = np.zeros(section.plane.grid_shape, bool)
        middle[tuple(n // 2 for n in middle.shape)] = True
        seen = Seen()
        for fixed_mask in (left.tolist(), left * 2.0):
            assert langslice.register(section, seen, fixed_mask=fixed_mask, moving_mask=middle)
        assert langslice.register(section, seen)
        for fixed_mask, moving_mask in seen.masks[:2]:
            weights = np.asarray(fixed_mask.array)
            assert weights.dtype == np.float32 and np.array_equal(weights, left.astype(np.float32))
            assert np.array_equal(np.asarray(moving_mask.array) > 0, middle)
        assert seen.masks[2] == (None, None) and job.section(SECTION).affine is None
        for given, words in (
            ({"fixed_mask": np.zeros((3, 3))}, "a fixed image grid mask is"),
            ({"fixed_mask": "none"}, "a section mask is a"),
            ({"moving_mask": job.atlas.regions("CTX")}, "moving_mask is a bool array"),
            ({"moving_mask": np.ones((1, 1), bool)}, "moving_mask is a bool array"),
        ):
            made = langslice.register(section, Seen(), **given)
            assert not made and words in made.failed[0].refusal.message


def test_marked_damage_is_an_atlas_mask_widened_by_its_margin() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert not langslice.damage_mask(job.section(SECTION), margin_um=9.0).any()
        assert job.mark_damage(SECTION, ["CTX:left"], note="lost").damaged
        section = job.section(SECTION)
        plane = section.plane
        marked = langslice.damage_mask(section)
        expected = plane.mask(job.atlas.regions("CTX:left")).reshape(plane.grid_shape)
        assert marked.any() and np.array_equal(marked, expected)
        margin_um = damage_margin_um(section)
        zone = langslice.damage_mask(section, margin_um=margin_um)
        grown = langslice.dilate(marked, margin_um, um_per_px=min(plane.px_um))
        assert zone.sum() > marked.sum() and np.array_equal(zone, grown)
        assert np.array_equal(langslice.damage_mask(section, plane), marked)


def test_a_hemisphere_mark_says_which_half_of_the_picture_it_lies_on() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        marked = job.mark_damage(SECTION, ["CTX:left"], note="lost")
        half = marked.shown_as["CTX:left"]
        assert half in {"shown_left", "shown_right", "shown_top", "shown_bottom"}
        assert half in marked.pictures[0].caption
        by_hemisphere = langslice.damage_mask(job.section(SECTION))
        job.mark_damage(SECTION, [f"CTX:{half}"], note="lost")
        assert np.array_equal(langslice.damage_mask(job.section(SECTION)), by_hemisphere)


def test_tissue_is_widened_and_split_into_pieces_keeping_every_pixel() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        um = section.spacing_mm * 1000.0
        rows, cols = np.mgrid[0:height, 0:width]
        radius = min(width, height) // 6
        left = (cols - width // 3) ** 2 + (rows - height // 2) ** 2 <= radius**2
        right = (cols - 2 * width // 3) ** 2 + (rows - height // 2) ** 2 <= radius**2
        wide = langslice.dilate(left, 10 * um, um_per_px=um)
        assert wide.dtype == bool and wide.sum() > left.sum() and not np.any(left & ~wide)
        assert langslice.dilate(left, -2 * um, um_per_px=um).sum() < left.sum()
        assert langslice.dilate(left * 1.0, 10 * um, um_per_px=um).dtype == np.float32
        found = langslice.pieces(section, left.tolist(), min_area_mm2=0.0)
        assert len(found) == 1 and np.array_equal(found[0], left)
        bridge = (abs(rows - height // 2) <= 1) & (cols > width // 3) & (cols < 2 * width // 3)
        tissue = (left | right | bridge).astype(np.float32)
        least = 0.2 * float(left.sum()) * section.spacing_mm**2
        assert len(langslice.pieces(section, tissue=tissue, min_area_mm2=least)) == 1
        split = langslice.pieces(section, tissue=tissue, min_area_mm2=least, split_um=4 * um)
        together = np.sum([piece.astype(int) for piece in split], axis=0)
        assert len(split) == 2 and together.max() == 1 and np.array_equal(together > 0, tissue > 0)


def test_a_picture_half_marks_the_half_the_picture_shows_on_a_section_turned_upside_down() -> None:
    """On a section placed turned 180 degrees the animal's left is drawn on the other half, and
    a fit leaves out the half the damage picture shades: the one ``shown_as`` names."""
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        upside_down = np.array([[-1.0, 0.0, width - 1.0], [0.0, -1.0, height - 1.0], [0, 0, 1]])
        assert job.write([section.transform_from(TRUE_PLACEMENT @ upside_down)]).ok
        upright = job.mark_damage(SECTION, ["CTX:left"], note="lost")
        by_hemisphere = langslice.damage_mask(job.section(SECTION))
        half = upright.shown_as["CTX:left"]
        job.mark_damage(SECTION, [f"CTX:{half}"], note="lost")
        assert by_hemisphere.any()
        assert np.array_equal(langslice.damage_mask(job.section(SECTION)), by_hemisphere)
