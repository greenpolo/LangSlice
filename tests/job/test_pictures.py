"""Pictures a script asks for: look's modes and options, a zoom on a box or a region, an overlay
unwarped under its borders, sheets of any size, pictures at other planes that write nothing,
numbers apart across handles, and the same pictures however many cores draw them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from PIL import Image

import langslice
from langslice.core.atlas.planes import SlicePlane
from tests.refusals import refused
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, opened_again, place_affine, slab_job

FIRST, SECOND, THIRD = POSITIONS
TILTED = {"pitch_deg": 4.0, "yaw_deg": -3.0}
BOX = [10, 10, 120, 120]


def test_an_overlay_takes_looks_options_and_draws_the_section_unwarped() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        plain = section.overlay(resolution=400)
        faint = section.overlay(resolution=400, atlas_opacity=0.0, highlight=["STR"])
        alone = section.overlay(resolution=400, highlight=["STR"], highlight_only=True)
        assert plain.image.width == faint.image.width
        assert not np.array_equal(np.asarray(faint.image), np.asarray(plain.image))
        assert not np.array_equal(np.asarray(alone.image), np.asarray(faint.image))
        unwarped = section.overlay(resolution=300, space="section")
        assert unwarped.image.width == section.raster(long_edge=300).array.shape[1]
        assert FIRST in unwarped.caption
        coarse = section.overlay(resolution=300, space="section", depth=2)
        assert coarse.image.size == unwarped.image.size
        assert not np.array_equal(np.asarray(coarse.image), np.asarray(unwarped.image))
        with refused(match="colour"):
            section.overlay(colour="red")
        with refused(match="image, images and depth"):
            section.overlay(space="section", highlight=["STR"])
        sheet = job.pictures.sheet([plain, faint, alone, unwarped] * 5, columns=10)
        tile_aspect = plain.image.width / plain.image.height
        assert sheet.image.width / sheet.image.height == pytest.approx(5 * tile_aspect, rel=0.25)


def test_raster_without_pixel_size_uses_the_fit_scale() -> None:
    with slab_job(positions=POSITIONS, pixel_size_um=None) as job:
        section = job.section(FIRST)
        width, height = section.fixed_size
        same = section.raster(um_per_px=section.spacing_mm * 1000.0)
        assert same.array.shape[:2] == (height, width)
        coarser = section.raster(um_per_px=2000.0 * section.spacing_mm)
        assert abs(max(coarser.array.shape[:2]) - max(width, height) / 2) <= 1


def test_atlas_and_planes_pictures_take_cutting_angles_and_write_none() -> None:
    with slab_job(positions=POSITIONS) as job:
        atlas = job.look(mode="atlas", positions_mm=[0.15], cutting_angles=TILTED)
        assert "yaw -3" in atlas.pictures[0].caption
        planes = job.look(
            mode="planes", sections=[FIRST], positions_mm=[0.05, 0.15], cutting_angles=TILTED
        )
        caption = planes.pictures[0].caption
        assert "one scale" in caption and "0.15 mm" in caption
        angles = [(0, 0), (3, 0)]
        assert len(job.pictures.planes(FIRST, positions_mm=[0.05, 0.1], angles=angles)) == 2
        with refused(match="cutting_angles"):
            job.look(mode="overlay", cutting_angles=TILTED)
        with refused(match="takes"):
            job.look(mode="section", sections=[FIRST], atlas_layers=["borders"])
        with refused(match="planes"):
            job.look(mode="planes", sections=[], positions_mm=[0.05])
        assert job.status().cutting_angles_deg == {"pitch": 0.0, "yaw": 0.0}


def correlation(first: Image.Image, second: Image.Image) -> float:
    a, b = (np.asarray(held.convert("L"), float).ravel() for held in (first, second))
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def window(reply: Any) -> None:
    """The zoom window a reply's first picture saved in its ``view.json`` is ordered."""
    view = Path(reply.pictures[0].path).parent / "view.json"
    x0, y0, x1, y1 = json.loads(view.read_text(encoding="utf-8"))["recipe"]["args"]["zoom"]
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1


def test_a_zoom_draws_the_box_of_the_unzoomed_picture_again_and_saves_its_window() -> None:
    with slab_job(positions=POSITIONS) as job:
        whole = job.look(mode="overlay", sections=[FIRST]).pictures[0]
        zoomed = job.look(mode="overlay", sections=[FIRST], zoom=BOX)
        shown = zoomed.pictures[0]
        assert shown.number is not None and shown.number > (whole.number or 0)
        width = shown.image.width
        content = shown.image.crop((0, 0, width, width))
        for box, at_least, at_most in ((BOX, 0.6, 1.0), ((150, 100, 260, 210), -1.0, 0.3)):
            crop = whole.image.crop(tuple(box)).resize((width, width))
            assert at_least <= correlation(content, crop) <= at_most
        window(zoomed)
        window(job.look(mode="section", sections=[FIRST], zoom=BOX))
        window(job.look(mode="atlas", positions_mm=[0.15], zoom=BOX))
        small = job.look(mode="overlay", sections=[FIRST], region="CTX", resolution=300)
        assert small.pictures[0].image.width == 300
        with refused(match="one section"):
            job.look(mode="overlay", zoom=BOX)
        with refused(match="no area"):
            job.look(mode="overlay", sections=[FIRST], zoom=[5000, 5000, 6000, 6000])
        with refused(match="region zooms on one overlay"):
            job.look(mode="section", sections=[FIRST], region="CTX")


def saved(folder: Path) -> set[Path]:
    """Every file under *folder* but its cache of renders."""
    held = (path for path in folder.rglob("*") if path.is_file())
    return {path for path in held if path.relative_to(folder).parts[0] != "cache"}


def test_pictures_are_numbered_apart_across_handles_and_a_read_only_job_writes_none() -> None:
    with slab_job(positions=POSITIONS) as job, langslice.open_job(job.folder) as other:
        looked = [
            picture
            for handle in (job, other, job)
            for picture in handle.look(mode="section", sections=list(POSITIONS)).pictures
        ]
        assert all(picture.path is not None and picture.path.is_file() for picture in looked)
        numbers = [picture.number for picture in looked]
        assert numbers == list(range(numbers[0], numbers[0] + len(looked)))
        sheet = job.pictures.show(job.pictures.sheet(looked[:2], labels=["a", "b"]))[0]
        assert sheet.number == numbers[-1] + 1 and job.status().pictures == ()
        before = saved(Path(job.folder))
        dry = opened_again(job).look(mode="overlay", sections=[FIRST]).pictures
        assert [(picture.number, picture.path) for picture in dry] == [(sheet.number + 1, None)]
        assert saved(Path(job.folder)) == before


def drawn(job: Any, mode: str, cores: str) -> list[Any]:
    """Every picture of a look at all sections on *cores*: caption, size and pixels."""
    with mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": cores}):
        looked = job.look(mode=mode, sections=list(POSITIONS))
    return [(held.caption, held.image.size, held.image.tobytes()) for held in looked.pictures]


def test_sections_drawn_at_once_are_the_sections_drawn_one_at_a_time() -> None:
    with slab_job(positions=POSITIONS) as job:
        for mode in ("overlay", "section"):
            assert drawn(job, mode, "8") == drawn(job, mode, "1")


@pytest.mark.slow
def test_an_affine_fit_at_a_candidate_plane_writes_nothing() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform"]) as job:
        before = job.status().rows
        own = job.section(FIRST).slice_plane
        at = SlicePlane(POSITIONS[FIRST] + 0.05, own.pitch_deg, own.yaw_deg)
        registration = elastix(job.section(FIRST), at=at)[0]
        assert registration.picture().image.width > 0
        assert job.status().rows == before
    assert registration.kind == "affine" and registration.position_mm == at.position_mm
    assert registration.note.startswith("ElastixAffineRegistration")
