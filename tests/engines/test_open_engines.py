"""The engines opened to a script's own pieces: a solver of its own, an atlas
image of its own, a start of its own, Elastix's whole parameter map and its
B-spline, FireANTs' own settings."""

from __future__ import annotations

import numpy as np

from langslice import engines
from langslice.engines import FitPair
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

SECTION = "s0.png"


def test_a_solver_of_your_own_gives_a_deformation_and_an_affine() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        seen: list[FitPair] = []

        def still(pair: FitPair) -> np.ndarray:
            seen.append(pair)
            assert pair.fixed.shape == pair.moving.shape == pair.fixed_mask.shape
            assert pair.atlas_on_grid("annotation").shape == pair.fixed.shape
            width, height = section.fit_size
            assert pair.section_on_grid(np.ones((height, width))).shape == pair.fixed.shape
            return np.zeros((*pair.fixed.shape, 2), dtype=np.float32)

        made = engines.custom(section, still, detail="coarse", name="still")
        assert len(made) == 1 and not made.failed and seen
        native = section.frame().native_xy()
        assert np.abs(made[0].map - native).max() < 0.5
        shifted = engines.custom(
            section,
            lambda pair: np.array([[1.0, 0.0, 0.2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            kind="affine",
        )
        assert len(shifted) == 1 and not shifted.failed
        assert not np.allclose(shifted[0].matrix, section.fit_to_native)
        broken = engines.custom(section, lambda pair: np.zeros((2, 2)), detail="coarse")
        assert not broken and broken.failed


def test_an_atlas_image_of_your_own_is_fitted_and_sampled_by_name() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        name = job.atlas.add_image("painted", regions={"root": 0.2, "CTX": 1.0})
        assert name in job.atlas.images
        plane = np.asarray(section.plane.sample("painted"))
        assert plane.max() > 0.9 and np.isclose(plane[plane > 0].min(), 0.2, atol=0.05)
        made = engines.elastix(section, atlas_image="painted")
        assert len(made) == 1 and not made.failed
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
        brief = engines.elastix(section, parameters={"MaximumNumberOfIterations": 3})[0]
        assert brief.summary is not None
        moved = section.fit_to_native.copy()
        moved[:, 2] += [3.0, 0.0]
        started = engines.elastix(
            section, start=moved, parameters={"MaximumNumberOfIterations": 0}
        )[0]
        assert np.allclose(started.matrix, moved, atol=0.05)
        assert not np.allclose(plain.matrix, started.matrix)


def test_elastix_warps_with_its_bspline_and_fireants_takes_its_own_settings() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        warped = engines.elastix_warp(
            section, detail="coarse", parameters={"MaximumNumberOfIterations": 20}
        )
        assert len(warped) == 1 and not warped.failed, warped.failed
        assert warped[0].map.ndim == 3
        assert job.write(warped).ok
        brief = engines.fireants(
            section, detail="coarse", options={"iterations": [5, 5], "scales": [2, 1]}
        )
        assert len(brief) == 1 and not brief.failed, brief.failed
