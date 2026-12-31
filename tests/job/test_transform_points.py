"""``section.transform_points`` carries points between every frame of a section and
the atlas by one route, through the section's registration or a registration."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry.coordinate_space import CoordinateSpace
from langslice.core.refusal import RefusalCode, RefusedError
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s0.png"
SECTION_FRAMES = ("file", "working", "oriented", "fixed")


def _fit_points(width: int, height: int) -> np.ndarray:
    return np.array([[0.0, 0.0], [width - 1.0, height - 1.0], [width / 3, height / 2]])


def test_section_frames_round_trip_and_agree_with_a_rasters_own_matrices() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fixed_size
        fit = _fit_points(width, height)
        for frame in SECTION_FRAMES:
            there = section.transform_points(fit, src="fixed", dst=frame)
            back = section.transform_points(
                there, src=CoordinateSpace(frame), dst=CoordinateSpace.FIXED
            )
            assert np.allclose(back, fit, atol=1e-9), frame
        raster = section.raster(long_edge=64, oriented=False)
        on_raster = section.transform_points(fit, src="fixed", dst=raster)
        to_px = 1.0 / section.spacing_mm
        from_fit = np.linalg.inv(np.diag([to_px, to_px, 1.0]) @ raster.affine)
        expected = (from_fit @ np.c_[fit, np.ones(len(fit))].T).T[:, :2]
        assert np.allclose(on_raster, expected, atol=1e-9)
        file_points = section.transform_points(fit, src="fixed", dst="file")
        assert np.allclose(
            section.transform_points(file_points, src="file", dst="atlas_um"),
            section.to_atlas_um(file_points, grid="file"),
            atol=1e-9,
            equal_nan=True,
        )
        assert np.allclose(
            section.to_atlas_um(fit, grid="fixed"),
            section.transform_points(fit, src="fixed", dst="atlas_um"),
            atol=1e-9,
            equal_nan=True,
        )


def test_points_go_to_the_atlas_and_back_through_the_registration() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        fit = _fit_points(width, height)
        native = section.transform_points(fit, src="fixed", dst="native")
        frame = section
        assert np.allclose(native[1], frame.native_xy()[-1, -1], atol=1e-6)
        um = section.transform_points(native, src="native", dst="atlas_um")
        inside = np.isfinite(um).all(axis=1)
        assert inside.any()
        back = section.transform_points(um[inside], src="atlas_um", dst="native")
        assert np.allclose(back, native[inside], atol=1e-6)
        assert np.allclose(
            section.transform_points(um[inside], src="atlas_um", dst="fixed"),
            fit[inside],
            atol=1e-4,
        )
        stacked = section.transform_points(fit.reshape(1, 3, 2), src="fixed", dst="atlas_um")
        assert stacked.shape == (1, 3, 3)


def test_a_registration_carries_the_points_at_its_own_plane() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        frame = section
        width, height = section.fixed_size
        fit = _fit_points(width, height)
        moved = frame.fixed_to_moving.copy()
        moved[0, 2] += 3.0
        registration = section.transform_from(moved, digest=frame.digest)
        shifted = section.transform_points(
            fit, src="fixed", dst="native", registration=registration
        )
        assert np.allclose(
            shifted, section.transform_points(fit, src="fixed", dst="native") + [3, 0]
        )
        elsewhere = registration.at(position_mm=POSITIONS[SECTION] + 0.1)
        here_um = section.transform_points(
            fit, src="fixed", dst="atlas_um", registration=registration
        )
        there_um = section.transform_points(
            fit, src="fixed", dst="atlas_um", registration=elsewhere
        )
        assert not np.allclose(here_um, there_um)
        warp = section.deformation_from(registration.map, digest=frame.digest)
        with pytest.raises(RefusedError) as refused:
            section.transform_points(here_um, src="atlas_um", dst="fixed", registration=warp)
        assert refused.value.code == RefusalCode.PRECONDITION


def test_an_unknown_frame_or_a_wrong_point_shape_is_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        with pytest.raises(RefusedError) as unknown:
            section.transform_points(np.zeros((1, 2)), src="pixels", dst="fixed")
        assert unknown.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as shaped:
            section.transform_points(np.zeros((1, 2)), src="atlas_um", dst="fixed")
        assert shaped.value.code == RefusalCode.BAD_ARGUMENT


def test_a_deformed_section_maps_through_its_deformation_both_ways() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        frame = section
        width, height = section.fixed_size
        fit = np.array([[width / 3, height / 2], [width / 2, height / 3]])
        plain_um = section.transform_points(fit, src="fixed", dst="atlas_um")
        bent = frame.native_xy().copy()
        bent[..., 0] += 1.5 * np.sin(np.linspace(0, np.pi, bent.shape[1]))[None, :]
        assert job.write([section.deformation_from(bent, digest=frame.digest)]).ok
        section = job.section(SECTION)
        um = section.transform_points(fit, src="fixed", dst="atlas_um")
        voxel_um = AllenSlab.resolution[2]
        columns = np.array([width / 3, width / 2]) / (width - 1)
        pushed_um = 1.5 * np.sin(np.pi * columns) * voxel_um
        assert np.allclose(um[:, 2] - plain_um[:, 2], pushed_um, atol=8.0)
        assert np.allclose(um[:, :2], plain_um[:, :2], atol=8.0)
        assert np.allclose(section.transform_points(um, src="atlas_um", dst="fixed"), fit, atol=0.2)


def test_flipped_and_turned_sections_carry_points_between_their_frames_by_hand() -> None:
    orientation = {
        "s0.png": {"flip": True, "rotation_deg": 0},
        "s1.png": {"flip": False, "rotation_deg": 90},
    }
    with slab_job(positions=POSITIONS, orientation=orientation) as job:
        fit = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 20.0]])
        flipped = job.section("s0.png")
        width, height = flipped.fixed_size
        for frame in ("file", "working"):
            carried = flipped.transform_points(fit, src="fixed", dst=frame)
            assert np.allclose(
                carried, [[width - 1.0, 0.0], [width - 11.0, 0.0], [width - 1.0, 20.0]]
            )
        assert np.allclose(flipped.transform_points(fit, src="fixed", dst="oriented"), fit)
        turned = job.section("s1.png")
        turned_width, turned_height = turned.fixed_size
        assert (turned_width, turned_height) == (height, width)
        carried = turned.transform_points(fit, src="fixed", dst="file")
        file_width = turned_height
        assert np.allclose(
            carried, [[file_width - 1.0, 0.0], [file_width - 1.0, 10.0], [file_width - 21.0, 0.0]]
        )
        assert np.allclose(turned.transform_points(carried, src="file", dst="fixed"), fit)
        plain = job.section("s2.png")
        assert np.allclose(plain.transform_points(fit, src="fixed", dst="file"), fit)
