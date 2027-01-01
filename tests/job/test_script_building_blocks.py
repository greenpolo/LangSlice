"""The building blocks a script composes its own method from, beyond the agent contract: the
atlas's planes, a section's rasters and frames on a turned and flipped section, points through a
registration not written, and pictures of the script's own saved as ``look`` saves its own."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from tests.refusals import refused
from tests.slab_job import POSITIONS, moved_placement, place_affine, slab_job

SECTION = "s0.png"


def test_the_atlas_refuses_planes_it_cannot_make() -> None:
    with slab_job(positions=POSITIONS) as job:
        for wrong, words in (
            ({}, "give position_mm"),
            ({"position_mm": 0.1, "sections": [SECTION]}, "give position_mm"),
            ({"position_mm": np.nan}, "are finite numbers"),
        ):
            with refused(match=words):
                job.atlas.planes(**wrong)


def test_rasters_frames_and_maps_agree_on_a_turned_and_flipped_section() -> None:
    orientation = {SECTION: {"rotation_deg": 90, "flip": True}}
    with slab_job(positions=POSITIONS, orientation=orientation) as job:
        start = job.section(SECTION)
        turned = start.transform_from(moved_placement(start, rotate_deg=5.0, scale=(1.05, 1.0)))
        assert job.write([turned]).ok
        section = job.section(SECTION)
        spacing_um = section.spacing_mm * 1000.0
        small = section.raster(long_edge=40)
        coarse = section.raster(um_per_px=spacing_um * 2.0)
        channel = section.raster(section.channels[0], long_edge=max(section.file_size))
        assert max(small.array.shape[:2]) == 40
        assert coarse.spacing[0] * 1000.0 == pytest.approx(spacing_um * 2.0, rel=0.02)
        assert sorted(channel.array.shape[:2]) == sorted(section.file_size)
        corners = np.array([[0.0, 0.0], [10.0, 5.0], [3.0, 30.0]])
        for held in (small, coarse, channel):
            there = section.transform_points(corners, src=held, dst="fixed")
            back = section.transform_points(there, src="fixed", dst=held)
            assert np.allclose(back, corners, atol=1e-9)
        on_file = section.transform_points(corners, src="fixed", dst=channel)
        assert np.allclose(
            section.transform_points(corners, src="fixed", dst="file"),
            section.transform_points(on_file, src=channel, dst="file"),
            atol=1e-9,
        )
        moved = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
        moved[0, 2] += 2.5
        assert np.allclose(section.transform_from(moved).matrix, moved[:2], atol=1e-6)
        labels = section.plane.sample("annotation", xy=section.native_xy(moved[:2]))
        assert labels.shape == section.native_xy().shape[:2] and (labels > 0).any()
        assert np.allclose(section.native_xy(stride=2), section.native_xy()[::2, ::2])
        for wrong in (
            lambda: section.native_xy(np.eye(2)),
            lambda: section.native_xy(warp="bogus"),
            lambda: section.native_xy(stride=0),
            lambda: section.raster(long_edge=40, um_per_px=20.0),
            lambda: section.raster(section.channels[0], images=[section.channels[0]]),
            lambda: section.deformation_from(np.zeros((3, 3, 2))),
            lambda: section.transform_points([[10.0, 10.0]], src="canvas", dst="atlas_um"),
        ):
            with refused(match="."):
                wrong()


def test_a_scripts_own_pictures_are_saved_as_look_saves_its_own() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        pictures, section = job.pictures, job.section(SECTION)
        before = job.status().rows
        candidate = pictures.show(section.overlay(section.placed_at(0.12)))[0]
        view = json.loads((candidate.path.parent / "view.json").read_text(encoding="utf-8"))
        assert view["tool"] == "script" and view["sections"] == [SECTION]
        assert view["arguments"]["unwritten"] and "NOT written" in candidate.caption
        standing = pictures.show(section.overlay())[0]
        assert "NOT written" not in standing.caption and pictures.show(standing) == [standing]
        looked = job.look(mode="overlay", sections=[SECTION])
        assert standing.image.size == looked.pictures[0].image.size
        own = np.zeros((40, 60), dtype=np.float32)
        own[10:30, 20:40] = 7.0
        mine = pictures.show(
            [pictures.sheet([own, own > 0, Image.new("RGB", (60, 40), "red")]), own],
            caption="my own",
            sections=[SECTION],
        )
        assert mine[1].number == mine[0].number + 1 and "my own" in mine[0].caption
        assert np.asarray(mine[1].image).max() == 255
        with refused(match="at least one"):
            pictures.sheet([])
        with refused(match="uint8"):
            pictures.sheet([np.zeros((2, 2, 2))])
        assert job.status().rows == before


def test_points_go_through_a_registration_not_written_at_its_own_plane() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        fit = np.array([[0.0, 0.0], [width - 1.0, height - 1.0], [width / 3, height / 2]])
        moved = section.fixed_to_moving.copy()
        moved[0, 2] += 3.0
        registration = section.transform_from(moved)
        native = section.transform_points(fit, src="fixed", dst="native")
        shifted = section.transform_points(
            fit, src="fixed", dst="native", registration=registration
        )
        assert np.allclose(shifted, native + np.array([3, 0]))
        here, there = (
            section.transform_points(fit, src="fixed", dst="atlas_um", registration=held)
            for held in (registration, registration.at(position_mm=POSITIONS[SECTION] + 0.1))
        )
        assert not np.allclose(here, there)
        warp = section.deformation_from(registration.map)
        with refused(match="displacement field is not inverted"):
            section.transform_points(here, src="atlas_um", dst="fixed", registration=warp)
        with refused(match="got 'pixels'"):
            section.transform_points(np.zeros((1, 2)), src="pixels", dst="fixed")
        with refused(match="xy in atlas_um is"):
            section.transform_points(np.zeros((1, 2)), src="atlas_um", dst="fixed")
