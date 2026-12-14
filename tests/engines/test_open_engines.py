"""The engines opened to a script's own pieces: a solver of its own, an atlas
image of its own, a start of its own, Elastix's whole parameter map and its
B-spline, FireANTs' own settings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from langslice import engines
from langslice.engines import FitPair
from tests.deformable_synthetic import STR
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

pytestmark = pytest.mark.slow

SECTION = "s0.png"


def test_a_solver_of_your_own_gives_a_deformation_and_an_affine() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        seen: list[FitPair] = []
        shift_mm = 0.1

        def shifted_in_x(pair: FitPair) -> np.ndarray:
            seen.append(pair)
            assert pair.fixed.shape == pair.moving.shape == pair.fixed_mask.shape
            assert pair.atlas_on_grid("annotation").shape == pair.fixed.shape
            width, height = section.fit_size
            assert pair.section_on_grid(np.ones((height, width))).shape == pair.fixed.shape
            field = np.zeros((*pair.fixed.shape, 2), dtype=np.float32)
            field[..., 0] = shift_mm
            return field

        made = engines.custom(section, shifted_in_x, detail="coarse", name="shifted")
        assert len(made) == 1 and not made.failed and seen
        native = section.frame().native_xy()
        scale = section.fit_to_native[0, 0]
        expected_px = shift_mm / seen[0].spacing_mm[0] * scale
        moved = (made[0].map - native).reshape(-1, 2).mean(axis=0)
        assert moved[0] == pytest.approx(expected_px, abs=0.05)
        assert abs(moved[1]) < 0.1 * expected_px
        translated = engines.custom(
            section,
            lambda pair: np.array([[1.0, 0.0, 0.2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            kind="affine",
        )
        assert len(translated) == 1 and not translated.failed
        step = translated[0].matrix - section.fit_to_native
        assert np.allclose(step[:, :2], 0.0, atol=1e-6)
        assert step[0, 2] == pytest.approx(0.2 / seen[0].spacing_mm[0] * scale, abs=0.05)
        assert abs(step[1, 2]) < 0.1
        broken = engines.custom(section, lambda pair: np.zeros((2, 2)), detail="coarse")
        assert not broken and broken.failed


def test_the_regions_a_solver_is_restricted_to_or_excludes_reach_its_masks() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)

        def masks(**options: object) -> FitPair:
            seen: list[FitPair] = []

            def solver(pair: FitPair) -> np.ndarray:
                seen.append(pair)
                return np.zeros((*pair.fixed.shape, 2), dtype=np.float32)

            engines.custom(section, solver, detail="coarse", **options)
            return seen[0]

        whole = masks()
        only = masks(restrict_to=["STR"])
        without = masks(exclude=["STR"])
        striatum = whole.atlas_on_grid("annotation") == STR
        assert striatum.any()
        assert 0 < only.moving_mask.sum() < whole.moving_mask.sum() / 4
        assert np.array_equal(only.moving_mask & whole.moving_mask, only.moving_mask)
        assert only.fixed_mask.sum() == only.moving_mask.sum()
        assert not (without.moving_mask & striatum).any()
        assert without.moving_mask.sum() > whole.moving_mask.sum() / 2


def test_an_atlas_image_of_your_own_is_fitted_and_sampled_by_name() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        name = job.atlas.add_image("painted", regions={"root": 0.2, "CTX": 1.0})
        assert name in job.atlas.images
        plane = np.asarray(section.plane.sample("painted"))
        assert plane.max() > 0.9 and np.isclose(plane[plane > 0].min(), 0.2, atol=0.05)
        painted = engines.elastix(section, atlas_image="painted")
        plain = engines.elastix(section)
        assert len(painted) == 1 and not painted.failed
        assert not np.allclose(painted[0].matrix, plain[0].matrix, atol=0.05)
        job.atlas.add_image("painted", np.zeros_like(job.atlas.volume("annotation"), np.float32))
        assert float(np.asarray(section.plane.sample("painted")).max()) == 0.0


def test_elastix_takes_a_start_its_parameter_map_and_a_rigid_transform() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        plain = engines.elastix(section)[0]
        rigid = engines.elastix(section, transform="rigid")[0]
        before = np.vstack([section.fit_to_native, [0.0, 0.0, 1.0]])
        after = np.vstack([rigid.matrix[:2], [0.0, 0.0, 1.0]])
        step = (np.linalg.inv(before) @ after)[:2, :2]
        assert np.allclose(step.T @ step, np.eye(2), atol=1e-6)
        moved = section.fit_to_native.copy()
        moved[:, 2] += [3.0, 0.0]
        started = engines.elastix(
            section, start=moved, parameters={"MaximumNumberOfIterations": 0}
        )[0]
        assert np.allclose(started.matrix, moved, atol=0.05)
        assert not np.allclose(plain.matrix, started.matrix)


def test_elastix_and_fireants_recover_the_known_field_and_fireants_takes_its_own_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_bump, second_bump = (96, 104), (112, 184)
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        native = section.frame().native_xy()
        warped = engines.elastix_warp(
            section, detail="coarse", parameters={"MaximumNumberOfIterations": 20}
        )
        assert len(warped) == 1 and not warped.failed, warped.failed
        assert list(working.iterdir()) == []
        moved = warped[0].map - native
        assert moved[first_bump] == pytest.approx([1.8, 0.6], abs=0.5)
        assert moved[second_bump] == pytest.approx([-1.0, -1.4], abs=0.5)
        assert job.write(warped).ok
        brief = engines.fireants(
            section, detail="coarse", options={"iterations": [5, 5], "scales": [2, 1]}
        )
        full = engines.fireants(section, detail="coarse")
        assert len(brief) == 1 and not brief.failed, brief.failed
        assert len(full) == 1 and not full.failed, full.failed
        short = (brief[0].map - native)[first_bump]
        long = (full[0].map - native)[first_bump]
        assert long[0] > 0.3 and np.linalg.norm(long) > 3 * np.linalg.norm(short)
