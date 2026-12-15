"""``section.map_points`` carries points between every frame of a section and
the atlas by one route, through the section's registration or a proposal."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry.frames import Frame
from langslice.core.refusal import RefusalCode, RefusedError
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"
SECTION_FRAMES = ("file", "working", "oriented", "fit")


def _fit_points(width: int, height: int) -> np.ndarray:
    return np.array([[0.0, 0.0], [width - 1.0, height - 1.0], [width / 3, height / 2]])


def test_section_frames_round_trip_and_agree_with_a_rasters_own_matrices() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fit_size
        fit = _fit_points(width, height)
        for frame in SECTION_FRAMES:
            there = section.map_points(fit, src="fit", dst=frame)
            back = section.map_points(there, src=Frame(frame), dst=Frame.FIT)
            assert np.allclose(back, fit, atol=1e-9), frame
        raster = section.raster(long_edge=64, oriented=False)
        on_raster = section.map_points(fit, src="fit", dst=raster)
        to_px = 1.0 / section.mm_per_px
        from_fit = np.linalg.inv(np.diag([to_px, to_px, 1.0]) @ raster.affine)
        expected = (from_fit @ np.c_[fit, np.ones(len(fit))].T).T[:, :2]
        assert np.allclose(on_raster, expected, atol=1e-9)
        file_points = section.map_points(fit, src="fit", dst="file")
        assert np.allclose(
            section.map_points(file_points, src="file", dst="atlas_um"),
            section.to_atlas_um(file_points, grid="file"),
            atol=1e-9,
            equal_nan=True,
        )
        assert np.allclose(
            section.to_atlas_um(fit, grid="fit"),
            section.map_points(fit, src="fit", dst="atlas_um"),
            atol=1e-9,
            equal_nan=True,
        )


@pytest.mark.slow
def test_points_go_to_the_atlas_and_back_through_the_registration() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fit_size
        fit = _fit_points(width, height)
        native = section.map_points(fit, src="fit", dst="native")
        frame = section.frame()
        assert np.allclose(native[1], frame.native_xy()[-1, -1], atol=1e-6)
        um = section.map_points(native, src="native", dst="atlas_um")
        inside = np.isfinite(um).all(axis=1)
        assert inside.any()
        back = section.map_points(um[inside], src="atlas_um", dst="native")
        assert np.allclose(back, native[inside], atol=1e-6)
        assert np.allclose(
            section.map_points(um[inside], src="atlas_um", dst="fit"), fit[inside], atol=1e-4
        )
        stacked = section.map_points(fit.reshape(1, 3, 2), src="fit", dst="atlas_um")
        assert stacked.shape == (1, 3, 3)


@pytest.mark.slow
def test_a_proposal_carries_the_points_at_its_own_plane() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        frame = section.frame()
        width, height = section.fit_size
        fit = _fit_points(width, height)
        moved = frame.fit_to_native()[:2].copy()
        moved[0, 2] += 3.0
        proposal = section.transform_from(moved, digest=frame.digest)
        shifted = section.map_points(fit, src="fit", dst="native", proposal=proposal)
        assert np.allclose(shifted, section.map_points(fit, src="fit", dst="native") + [3, 0])
        elsewhere = proposal.at(position_mm=POSITIONS[SECTION] + 0.1)
        here_um = section.map_points(fit, src="fit", dst="atlas_um", proposal=proposal)
        there_um = section.map_points(fit, src="fit", dst="atlas_um", proposal=elsewhere)
        assert not np.allclose(here_um, there_um)
        warp = section.deformation_from(proposal.map, digest=frame.digest)
        with pytest.raises(RefusedError) as refused:
            section.map_points(here_um, src="atlas_um", dst="fit", proposal=warp)
        assert refused.value.code == RefusalCode.PRECONDITION


def test_an_unknown_frame_or_a_wrong_point_shape_is_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        with pytest.raises(RefusedError) as unknown:
            section.map_points(np.zeros((1, 2)), src="pixels", dst="fit")
        assert unknown.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as shaped:
            section.map_points(np.zeros((1, 2)), src="atlas_um", dst="fit")
        assert shaped.value.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_a_deformed_section_maps_through_its_deformation_both_ways() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        frame = section.frame()
        width, height = section.fit_size
        fit = np.array([[width / 3, height / 2], [width / 2, height / 3]])
        plain_um = section.map_points(fit, src="fit", dst="atlas_um")
        bent = frame.native_xy().copy()
        bent[..., 0] += 1.5 * np.sin(np.linspace(0, np.pi, bent.shape[1]))[None, :]
        assert job.write([section.deformation_from(bent, digest=frame.digest)]).ok
        section = job.section(SECTION)
        um = section.map_points(fit, src="fit", dst="atlas_um")
        voxel_um = AllenSlab.resolution[2]
        columns = np.array([width / 3, width / 2]) / (width - 1)
        pushed_um = 1.5 * np.sin(np.pi * columns) * voxel_um
        assert np.allclose(um[:, 2] - plain_um[:, 2], pushed_um, atol=8.0)
        assert np.allclose(um[:, :2], plain_um[:, :2], atol=8.0)
        assert np.allclose(section.map_points(um, src="atlas_um", dst="fit"), fit, atol=0.2)


def test_flipped_and_turned_sections_carry_points_between_their_frames_by_hand() -> None:
    orientation = {
        "s0.png": {"flip": True, "rotation_deg": 0},
        "s1.png": {"flip": False, "rotation_deg": 90},
    }
    with slab_job(positions=POSITIONS, orientation=orientation) as job:
        fit = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 20.0]])
        flipped = job.section("s0.png")
        width, height = flipped.fit_size
        for frame in ("file", "working"):
            carried = flipped.map_points(fit, src="fit", dst=frame)
            assert np.allclose(
                carried, [[width - 1.0, 0.0], [width - 11.0, 0.0], [width - 1.0, 20.0]]
            )
        assert np.allclose(flipped.map_points(fit, src="fit", dst="oriented"), fit)
        turned = job.section("s1.png")
        turned_width, turned_height = turned.fit_size
        assert (turned_width, turned_height) == (height, width)
        carried = turned.map_points(fit, src="fit", dst="file")
        file_width = turned_height
        assert np.allclose(
            carried, [[file_width - 1.0, 0.0], [file_width - 1.0, 10.0], [file_width - 21.0, 0.0]]
        )
        assert np.allclose(turned.map_points(carried, src="file", dst="fit"), fit)
        plain = job.section("s2.png")
        assert np.allclose(plain.map_points(fit, src="fit", dst="file"), fit)
