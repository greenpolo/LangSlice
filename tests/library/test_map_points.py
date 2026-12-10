"""``section.map_points`` carries points between every frame of a section and
the atlas by one route, through the section's registration or a proposal."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry.frames import Frame
from langslice.core.refusal import RefusalCode, Refused
from tests.synthetic_job import POSITIONS, synthetic_job

SECTION = "s0.png"
SECTION_FRAMES = ("file", "working", "oriented", "fit")


def _fit_points(width: int, height: int) -> np.ndarray:
    return np.array([[0.0, 0.0], [width - 1.0, height - 1.0], [width / 3, height / 2]])


def test_section_frames_round_trip_and_agree_with_a_rasters_own_matrices() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        width, height = section.fit_size
        fit = _fit_points(width, height)
        for frame in SECTION_FRAMES:
            there = section.map_points(fit, src="fit", dst=frame)
            back = section.map_points(there, src=Frame(frame), dst=Frame.FIT)
            assert np.allclose(back, fit, atol=1e-9), frame
        raster = section.raster(long_edge=64, oriented=False)
        on_raster = section.map_points(fit, src="fit", dst=raster)
        expected = (raster.from_fit @ np.c_[fit, np.ones(len(fit))].T).T[:, :2]
        assert np.allclose(on_raster, expected, atol=1e-9)
        file_points = section.map_points(fit, src="fit", dst="file")
        assert np.allclose(
            section.map_points(file_points, src="file", dst="atlas_um"),
            section.to_atlas_um(file_points, grid="file"),
            atol=1e-6,
            equal_nan=True,
        )


def test_points_go_to_the_atlas_and_back_through_the_registration() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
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


def test_a_proposal_carries_the_points_at_its_own_plane() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        section = job.section(SECTION)
        frame = section.frame()
        width, height = section.fit_size
        fit = _fit_points(width, height)
        moved = frame.linear_section_to_atlas.copy()
        moved[0, 2] += 3.0
        proposal = section.transform_from(moved, digest=frame.digest)
        shifted = section.map_points(fit, src="fit", dst="native", proposal=proposal)
        assert np.allclose(shifted, section.map_points(fit, src="fit", dst="native") + [3, 0])
        elsewhere = proposal.at(position_mm=POSITIONS[SECTION] + 0.1)
        here_um = section.map_points(fit, src="fit", dst="atlas_um", proposal=proposal)
        there_um = section.map_points(fit, src="fit", dst="atlas_um", proposal=elsewhere)
        assert not np.allclose(here_um, there_um)
        warp = section.deformation_from(proposal.map, digest=frame.digest)
        with pytest.raises(Refused) as refused:
            section.map_points(here_um, src="atlas_um", dst="fit", proposal=warp)
        assert refused.value.code == RefusalCode.PRECONDITION


def test_an_unknown_frame_or_a_wrong_point_shape_is_refused() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        with pytest.raises(Refused) as unknown:
            section.map_points(np.zeros((1, 2)), src="pixels", dst="fit")
        assert unknown.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(Refused) as shaped:
            section.map_points(np.zeros((1, 2)), src="atlas_um", dst="fit")
        assert shaped.value.code == RefusalCode.BAD_ARGUMENT


def test_a_deformed_section_maps_through_its_deformation_both_ways() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        section = job.section(SECTION)
        frame = section.frame()
        bent = frame.native_xy().copy()
        bent[..., 0] += 1.5 * np.sin(np.linspace(0, np.pi, bent.shape[1]))[None, :]
        assert job.write([section.deformation_from(bent, digest=frame.digest)]).ok
        section = job.section(SECTION)
        width, height = section.fit_size
        fit = np.array([[width / 3, height / 2], [width / 2, height / 3]])
        um = section.map_points(fit, src="fit", dst="atlas_um")
        assert np.allclose(um, section.to_atlas_um(fit, grid="fit"), atol=1e-3)
        assert np.allclose(section.map_points(um, src="atlas_um", dst="fit"), fit, atol=0.05)
