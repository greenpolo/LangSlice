"""A picture is one type wherever it is held, and it is saved one way.

A tool's reply gives its pictures as saved ``Picture`` objects.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.slab_job import POSITIONS, slab_job

FIRST, SECOND, THIRD = POSITIONS


def test_a_replys_pictures_are_saved_pictures_a_sheet_takes() -> None:
    with slab_job(positions=POSITIONS) as job:
        looked = job.look(mode="overlay", sections=[FIRST, SECOND], sheet=False)
        assert len(looked.pictures) == 2
        assert all(
            picture.path is not None and picture.path.is_file() for picture in looked.pictures
        )
        assert [picture.number for picture in looked.pictures] == [
            entry["id"] for entry in looked["pictures"]
        ]
        sheet = job.pictures.show(job.pictures.sheet(looked.pictures, labels=["a", "b"]))[0]
        assert sheet.number == looked.pictures[1].number + 1
        assert job.zoom(picture=sheet.number, box=[10, 30, 100, 120])["status"] == "ok"
        idle = job.status()
        assert idle.pictures == [] and "pictures" not in idle


def test_a_mirrored_transform_keeps_its_size_in_the_planes_picture() -> None:
    from types import SimpleNamespace

    from langslice.core.pictures.look import section_size

    def held(scale_x: float, scale_y: float) -> Any:
        parameters = SimpleNamespace(scale_x=scale_x, scale_y=scale_y)
        return SimpleNamespace(transform=SimpleNamespace(physical=parameters))

    assert section_size(held(1.2, 1.2)) == pytest.approx(1.2)
    assert section_size(held(1.2, -1.2)) == pytest.approx(1.2)
    assert section_size(held(-0.8, 0.8)) == pytest.approx(0.8)
    assert section_size(SimpleNamespace(transform=None)) == 1.0


def test_raster_without_pixel_size_uses_the_fit_scale() -> None:
    with slab_job(positions=POSITIONS, pixel_size_um=None) as job:
        section = job.section("s0.png")
        width, height = section.fixed_size
        raster = section.raster(um_per_px=section.spacing_um)
        assert raster.array.shape[:2] == (height, width)
        coarser = section.raster(um_per_px=2 * section.spacing_um)
        assert abs(max(coarser.array.shape[:2]) - max(width, height) / 2) <= 1


def test_look_names_atlas_layers_when_borders_is_asked_as_a_layer() -> None:
    """Pairs round 2: asking ``layers=["borders"]`` is refused, naming ``atlas_layers``."""
    with slab_job(positions=POSITIONS) as job:
        looked = job.look(mode="section", sections=[FIRST], layers=["borders"])
    assert looked["status"] != "ok"
    assert "atlas_layers" in str(looked), looked
